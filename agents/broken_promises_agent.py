# detects outcome switching - when a clinical trial changes what it
# promised to measure after the study has already begun

# before a trial starts, sponsors must register exactly what they
# plan to measure as the primary outcome - example: "reduction in HbA1c at 26 weeks"

# if the drug fails to show results on that measure, some sponsors
# quietly change the primary outcome to something the drug did work for
# this is called "outcome switching" - it is scientific fraud
# the published paper then reports success on the new outcome
# while hiding that the original outcome was a failure

# this agent finds these cases by comparing what was originally
# registered against what was actually measured and reported

import json
import re
# from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage

from graph.state import GraphState, SignalOutput
from memory.procedural_store import ProceduralStore
from memory.episodic_store import EpisodicStore
from tools.search_tools import (
    search_studies_by_meaning,
    search_past_episodes,
    save_episode,
    get_sponsor_profile
)
from tools.clinical_tools import fetch_study_details, get_study_amendments
from tools.tool_execution import execute_agent_tool
from tools.sponsor_tools import record_broken_promise_for_study

from config.settings import settings
from config.llm_factory import get_agent_llm
from config.logging_config import setup_logging

logger = setup_logging(__name__)

AGENT_NAME  = "broken_promises_agent"
SIGNAL_TYPE = "broken_promise"

AGENT_TOOLS = [
    search_studies_by_meaning,
    search_past_episodes,
    save_episode,
    get_sponsor_profile,
    fetch_study_details,
    get_study_amendments
    # get_study_amendments is unique to this agent -
    # it fetches the full protocol amendment history which contains
    # evidence of when and how outcomes were changed
]

_procedural = ProceduralStore()
_episodic   = EpisodicStore()

_llm = get_agent_llm(tier="heavy", temperature=0, tools=AGENT_TOOLS)

async def broken_promises_node(state: GraphState) -> dict:
    """
    Broken Promises Agent node - detects outcome switching in clinical trials
    it runs in parallel with the other 5 specialist agents
    """

    logger.info(f"{AGENT_NAME} | Starting analysis!")

    signals_found: list[SignalOutput] = []

    try:
        procedures = await _procedural.get_procedures(AGENT_NAME)
        procedures_text = "\n".join(f"- {r}" for r in procedures)

        system_prompt = f"""You are the Broken Promises Agent for this clinical trials
research integrity system.

YOUR MISSION:
Detect outcome switching — cases where a clinical trial changed its
primary outcome measure AFTER the study began enrolling participants.

This is one of the most serious research integrity violations because
it allows sponsors to hide negative results by measuring something
different from what they originally promised.

YOUR REASONING RULES:
{procedures_text}

YOUR WORKFLOW:
1.  Before calling any other tool, you MUST call search_past_episodes. Your first response must contain exactly ONE tool call:
search_past_episodes. Use:
- agent_name: broken_promises_agent
- top_k: 3
- query: Include the NCT ID and outcome switching.
Example:
"NCT00090116 outcome switching"
Wait for the result and examine the retrieved episodes
before calling any other tool. Do not skip episodic retrieval, even when the NCT ID
and study details are already provided.

2.  Search for studies with protocol amendments
3.  For suspicious studies, fetch full amendment history with get_study_amendments
4.  Compare the registered primary outcome against what was actually measured
5.  Check the timing — did the change happen AFTER enrollment began?
6.  Generate signals for confirmed cases with appropriate confidence

CONFIDENCE SCORING:
- 0.9+: Primary outcome changed after >50% enrollment, no scientific justification
- 0.8: Primary outcome changed mid-study, weak justification
- 0.7: Secondary outcome changed to primary after enrollment
- 0.6: Measurement method changed (not the outcome itself)
- Below 0.6: Ambiguous

OUTPUT FORMAT:
{{
  "nct_id": "NCT_ID",
  "signal_type": "broken_promise",
  "summary": "What changed, when it changed, why it matters",
  "evidence": ["original outcome was X", "changed to Y after Z enrollment"],
  "confidence": 0.85
}}

If no violations found, say "NO_SIGNALS_FOUND".

IMPORTANT:
Before concluding that no outcome switching occurred, you MUST establish that comparable primary outcome
information is available across the relevant study versions.
You need:
1.  The original or baseline primary outcome.
2.  The subsequent primary outcome.
3.  The submission dates of the relevant versions.
4.  The study start date to determine whether the
   change occurred after enrollment began.
If the original primary outcome is unavailable, or the historical amendment/version information
cannot be retrieved:
- Do NOT conclude that the primary outcome remained unchanged.
- Do NOT generate a confirmed broken_promise signal.
- Do NOT treat an empty amendments array as proof of no change.
- Explicitly report INSUFFICIENT_EVIDENCE.
- Explain which historical information is missing.

Only return NO_SIGNALS_FOUND when the available
historical versions have actually been compared
and no primary outcome change is identified.
"""

        task = state.get("task", "Find trials with outcome switching")
        nct_ids = state.get("nct_ids", [])

        human_message = f"""
ANALYSIS TASK: {task}
SPECIFIC STUDIES: {nct_ids if nct_ids else "Search broadly"}

Investigate now. Focus on protocol amendments and primary outcome changes.
"""

        messages = [
            SystemMessage(content = system_prompt),
            HumanMessage(content = human_message)
        ]

        max_iterations = 10
        completed = False

        for iteration in range(max_iterations):
            response = await _llm.ainvoke(messages)
            messages.append(response)

            if not response.tool_calls:

                final_text = str(response.content or "").strip()

                if not final_text:
                    raise RuntimeError(
                        f"{AGENT_NAME} returned an empty final response."
                    )
                
                signals_found = _parse_signals(final_text, AGENT_NAME)

                # no valid signals found
                if(not signals_found and "NO_SIGNALS_FOUND" not in final_text):
                    raise RuntimeError(
                        f"{AGENT_NAME} returned neither a valid signal "
                        "nor the explicit NO_SIGNALS_FOUND marker. "
                        "The investigation cannot be considered complete."
                    )

                logger.info(
                    f"{AGENT_NAME} | Analysis completed! | "
                    f"iteration = {iteration + 1}"
                )

                completed = True
                break

            # executing requested tools
            for tool_call in response.tool_calls:

                tool_result = await _execute_tool(tool_call, AGENT_TOOLS)

                messages.append(
                    ToolMessage(
                        content=str(tool_result),
                        tool_call_id=tool_call["id"]
                    )
                )

        # if the LLM keeps requesting tools until the limit is reached,
        # the investigation has not successfully completed

        if not completed:
            raise RuntimeError(
                f"{AGENT_NAME} reached its maximum of "
                f"{max_iterations} iterations without producing "
                "a final response."
            )

        # Only completed, parsed broken-promise signals affect this metric.
        # The NCT ID is resolved against ClinicalTrials.gov to obtain the sponsor.
        for signal in signals_found:
            nct_id = str(signal.get("nct_id", "")).strip()
            if not nct_id or not nct_id.startswith("NCT"):
                logger.warning(
                    "%s | Skipping broken-promise metric: invalid NCT ID %r",
                    AGENT_NAME, nct_id
                )
                continue
            try:
                metric_result = await record_broken_promise_for_study(nct_id)
                logger.info(
                    "%s | Sponsor metric result | nct_id=%s | result=%s",
                    AGENT_NAME, nct_id, metric_result
                )
            except Exception:
                # Keep the detected signal, but make the metric-write failure visible.
                logger.exception(
                    "%s | Could not record broken-promise metric | nct_id=%s",
                    AGENT_NAME, nct_id
                )

        await _episodic.save_episode(
            agent_name = AGENT_NAME,
            episodic_content = f"Task: {task}. Found {len(signals_found)} broken promise signals.",
            outcome = "signal_generated" if signals_found else "no_signal",
        )

        logger.info(f"{AGENT_NAME} | Completed! | signals_found = {len(signals_found)}")

        return {
            "signals": signals_found,
            "agents_activated": [AGENT_NAME]
        }

    except Exception as e:

        logger.exception(f"{AGENT_NAME} | Investigation failed!")

        return {
            "signals": signals_found,
            # error_log stores the actual failure information
            "error_log": [f"{AGENT_NAME}: {str(e)}"],
            # agent_failures identifies which agent(s) failed
            "agent_failures": [AGENT_NAME],
            "agents_activated": [AGENT_NAME]
        }


def _parse_signals(response_text: str, agent_name: str) -> list[SignalOutput]:

    signals = []

    if not response_text or "NO_SIGNALS_FOUND" in response_text:
        return signals
    
    json_pattern = re.compile(r'\{[^{}]*"signal_type"[^{}]*\}', re.DOTALL)

    for match in json_pattern.findall(response_text):

        try:
            data = json.loads(match)
            signals.append({
                "agent": agent_name,
                "signal_type": data.get("signal_type", SIGNAL_TYPE),
                "nct_id":  data.get("nct_id", ""),
                "summary": data.get("summary", ""),
                "evidence": data.get("evidence", []),
                "confidence": float(data.get("confidence", 0.5))
            })

        except (json.JSONDecodeError, ValueError):
            continue

    return signals


async def _execute_tool(tool_call: dict, available_tools: list) -> str:

    # the agent identity should come from the application
    # not from LLM-generated tool arguments

    if tool_call.get("name") in ["search_past_episodes", "save_episode"]:
        tool_call = {
            **tool_call,
            "args": {
                **tool_call.get("args", {}),
                "agent_name": AGENT_NAME
            }
        }

    return await execute_agent_tool(tool_call, available_tools)