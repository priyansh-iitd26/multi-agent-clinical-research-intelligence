# builds and evaluates the entire sponsor credibility profiles based
# on their entire history of behaviour across all studies in our database

# why track record matters :
# a single missing result could be an oversight
# five missing results from the same sponsor is a pattern
# this agent looks at the FULL PICTURE across all a sponsor's studies -
# not just the one being analysed right now
# it answers: "Is this sponsor generally trustworthy?"
# that context changes how we interpret every other signal
#  - a low credibility score + missing results = serious concern
#  - a high credibility score + missing results = likely oversight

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
    get_sponsor_profile,
    get_low_credibility_sponsors
)
from tools.clinical_tools import fetch_study_details, search_studies_by_condition
from tools.tool_execution import execute_agent_tool

from config.settings import settings
from config.logging_config import setup_logging

logger = setup_logging(__name__)

AGENT_NAME  = "track_record_agent"
SIGNAL_TYPE = "low_credibility"

AGENT_TOOLS = [
    search_studies_by_meaning,
    search_past_episodes,
    save_episode,
    get_sponsor_profile,
    get_low_credibility_sponsors,
    # get_low_credibility_sponsors is the key tool here -
    # it returns all sponsors below the credibility threshold,
    # which is exactly what this agent investigates
    fetch_study_details,
    search_studies_by_condition
]

_procedural = ProceduralStore()
_episodic   = EpisodicStore()

_llm = ChatGroq(
    model = settings.groq_chat_model,
    api_key = settings.groq_api_key,
    temperature = 0.1
).bind_tools(AGENT_TOOLS)


async def track_record_node(state: GraphState) -> dict:
    """
    the Track Record Agent node - evaluates sponsor credibility
    runs in parallel with the other 5 specialist agents
    """

    logger.info(f"{AGENT_NAME} | Starting analysis!")

    signals_found: list[SignalOutput] = []

    try:
        procedures = await _procedural.get_procedures(AGENT_NAME)
        procedures_text = "\n".join(f"- {r}" for r in procedures)

        system_prompt = f"""You are the Track Record Agent for this
clinical trials research integrity system.

YOUR MISSION:
Evaluate research sponsor credibility based on their complete history
of behaviour across ALL clinical trials in our database.

You build and maintain sponsor reputation profiles - identifying
sponsors with patterns of non-compliance, broken promises, or
consistent delays. A sponsor's track record contextualises every
other signal in the system.

YOUR REASONING RULES:
{procedures_text}

YOUR WORKFLOW:
1. Check past episodes for previous track record investigations
2. Use get_low_credibility_sponsors to find sponsors below threshold
3. For each concerning sponsor, get their full profile with get_sponsor_profile
4. Analyse the pattern of behaviour - is it systemic or isolated?
5. Generate LOW_CREDIBILITY signals for sponsors with confirmed patterns
6. Keep this investigation read-only. Do not update sponsor metrics;
   only agents with a dedicated, verified metric workflow may do that.

CONFIDENCE SCORING:
- 0.9+ : Credibility < 0.4, 10+ studies, consistent pattern
- 0.8  : Credibility < 0.5, 5+ studies, clear pattern
- 0.7  : Credibility < 0.6, 3+ studies, emerging pattern
- Below 0.65: Insufficient data

OUTPUT FORMAT:
{{
  "nct_id": "N/A or specific study if relevant",
  "signal_type": "low_credibility",
  "summary": "Sponsor name, credibility score, what the pattern shows",
  "evidence": ["X of Y studies missing results", "Z broken promises"],
  "confidence": 0.85
}}

If no sponsors below threshold found, say "NO_SIGNALS_FOUND".
"""

        task = state.get("task", "Evaluate sponsor credibility")
        nct_ids = state.get("nct_ids", [])

        human_message = f"""
ANALYSIS TASK: {task}
SPECIFIC STUDIES: {nct_ids if nct_ids else "Evaluate all sponsors in database"}

Begin your track record investigation now.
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
            episodic_content = f"Task: {task}. Found {len(signals_found)} low credibility signals.",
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
                "agent":       agent_name,
                "signal_type": data.get("signal_type", SIGNAL_TYPE),
                "nct_id":      data.get("nct_id", ""),
                "summary":     data.get("summary", ""),
                "evidence":    data.get("evidence", []),
                "confidence":  float(data.get("confidence", 0.5)),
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