# detects studies that are significantly delayed past their own
# stated completion date without filing any explanation

# a disclosed delay => sponsor filed an amendment explaining the extension
# -> Acceptable. Trials get delayed. Transparency is the key.
# a silent delay => trial is months/years past completion date,
# no amendment filed, no explanation given
# -> Suspicious. Why the silence?

# this agent specifically hunts for silent delays - the ones
# where something may have gone wrong but the sponsor went quiet

# COVID-19 EXCEPTION:
# delays between March 2020 and December 2022 often had legitimate
# COVID-related causes. The procedural memory rules account for this.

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
from tools.clinical_tools import (
    fetch_study_details,
    check_results_posted,
    get_study_amendments
)
from tools.tool_execution import execute_agent_tool
from tools.sponsor_tools import update_sponsor_delay_profile

from config.settings import settings
from config.logging_config import setup_logging

logger = setup_logging(__name__)

AGENT_NAME  = "timeline_agent"
SIGNAL_TYPE = "timeline_delay"

AGENT_TOOLS = [
    search_studies_by_meaning,
    search_past_episodes,
    save_episode,
    get_sponsor_profile,
    update_sponsor_delay_profile,
    fetch_study_details,
    check_results_posted,
    get_study_amendments
    # get_study_amendments is critical here -
    # it tells us whether a delay was disclosed (amendment filed)
    # or silent (no amendment, no explanation)
]

_procedural = ProceduralStore()
_episodic = EpisodicStore()

_llm = ChatGroq(
    model = settings.groq_chat_model,
    api_key = settings.groq_api_key,
    temperature = 0,
).bind_tools(AGENT_TOOLS)


async def timeline_node(state: GraphState) -> dict:
    """
    the Timeline Agent node - detects silent delays in clinical trials
    runs in parallel with the other 5 specialist agents
    """

    logger.info(f"{AGENT_NAME} | Starting analysis!")

    signals_found: list[SignalOutput] = []

    try:
        procedures = await _procedural.get_procedures(AGENT_NAME)
        procedures_text = "\n".join(f"- {r}" for r in procedures)

        system_prompt = f"""You are the Timeline Analyst Agent for this
clinical trials research integrity system.

YOUR MISSION:
Find clinical trials that are significantly past their stated completion date
WITHOUT having filed any amendment or explanation for the delay.

A disclosed delay is acceptable. A silent delay — where a trial goes
quiet past its deadline — is a red flag that warrants investigation.

YOUR REASONING RULES:
{procedures_text}

YOUR WORKFLOW:
1. Check past episodes for previous timeline investigations
2. Search for studies that appear delayed or past their completion date
3. Fetch full study details to confirm completion date and current status
4. Check amendments — was an extension officially filed?
5. If no amendment and significantly delayed → generate signal
   - EXCEPTION: COVID-19 exception - delays between March 2020 and December 2022 
                often had legitimate COVID-related causes - ignore these
6. Check sponsor profile — is this a pattern for this sponsor?
7. Record delay information using update_sponsor_delay_profile with the NCT ID
   and a positive delay_days value supported by the study record. This updates only
   the delay metric, never results compliance.

SILENCE THRESHOLD:
Only flag delays greater than 180 days (6 months) past completion date
with NO amendment filed. Minor delays are expected and acceptable.

CONFIDENCE SCORING:
- 0.9+ : 2+ years past completion, no amendment, no results, repeat offender
- 0.8  : 1-2 years past completion, no amendment, sponsor has prior delays
- 0.7  : 6-12 months past completion, no amendment, first-time delay
- 0.6  : 6 months past, no amendment, COVID period overlap possible
- Below 0.60: Borderline timing — send to human review

OUTPUT FORMAT:
{{
  "nct_id": "NCT_ID",
  "signal_type": "timeline_delay",
  "summary": "How many months/years delayed, whether amendment was filed",
  "evidence": ["completion date was X", "today is Y", "no amendment found"],
  "confidence": 0.80
}}

If no timeline violations found, say "NO_SIGNALS_FOUND".
"""

        task = state.get("task", "Find trials with unexplained timeline delays")
        nct_ids = state.get("nct_ids", [])

        human_message = f"""
ANALYSIS TASK: {task}
SPECIFIC STUDIES: {nct_ids if nct_ids else "Search broadly for delayed trials"}

Begin timeline investigation now. Focus on silent delays — no amendment filed.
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

        await _episodic.save_episode(
            agent_name = AGENT_NAME,
            episodic_content = f"Task: {task}. Found {len(signals_found)} timeline delay signals.",
            outcome = "signal_generated" if signals_found else "no_signal"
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
            "error_log": [f"{AGENT_NAME}: {str(e)}"],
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
                "nct_id": data.get("nct_id", ""),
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