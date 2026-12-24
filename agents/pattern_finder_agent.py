# finds cross-study patterns that no single human analyst reading one study
# at a time would ever notice

# what patterns it looks for :
#   - same drug being tested by multiple sponsors for the same condition
#     (why are so many companies testing this? what are they hiding?)
#   - a drug that failed Phase 2 being retried in a new disease area
#     (same mechanism, different disease - hoping no one notices)
#   - a sponsor consistently running trials in the same condition
#     with consistently poor compliance
#   - multiple trials from the same sponsor all missing results
#     in the same year (coordinated non-compliance?)

# pattern detection requires SIMULTANEOUS awareness of hundreds of studies
# a human analyst can deeply follow 10-15 studies at a time
# this agent holds all the studies in our database in its search context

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
from tools.clinical_tools import search_studies_by_condition, fetch_study_details
from tools.pubmed_tools import search_pubmed_by_query
from tools.tool_execution import execute_agent_tool

from config.settings import settings
from config.logging_config import setup_logging

logger = setup_logging(__name__)

AGENT_NAME  = "pattern_finder_agent"
SIGNAL_TYPE = "cross_study_pattern"

AGENT_TOOLS = [
    search_studies_by_meaning,
    search_past_episodes,
    save_episode,
    get_sponsor_profile,
    get_low_credibility_sponsors,
    search_studies_by_condition,
    fetch_study_details,
    search_pubmed_by_query,
    # search_pubmed_by_query is key for this agent -
    # papers that reference MULTIPLE trials reveal cross-study patterns
    # that would be invisible from the trial database alone
]

_procedural = ProceduralStore()
_episodic   = EpisodicStore()

_llm = ChatGroq(
    model = settings.groq_chat_model,
    api_key = settings.groq_api_key,
    temperature = 0.2
    # slightly higher temperature than other agents -
    # pattern finding requires more creative lateral thinking
    # to connect dots across different studies and sponsors
).bind_tools(AGENT_TOOLS)


async def pattern_finder_node(state: GraphState) -> dict:
    """
    the Pattern Finder Agent node - detects cross-study research patterns
    runs in parallel with the other 5 specialist agents
    """

    logger.info(f"{AGENT_NAME} | Starting analysis!")

    signals_found: list[SignalOutput] = []

    try:
        procedures = await _procedural.get_procedures(AGENT_NAME)
        procedures_text = "\n".join(f"- {r}" for r in procedures)

        system_prompt = f"""You are the Pattern Finder Agent for this
clinical trials research integrity system.

YOUR MISSION:
Detect research patterns that span multiple clinical trials -
the kind of signals that are completely invisible when reading
one study at a time but become obvious when you see the big picture.

You are the agent that finds what nobody else can find because
nobody else is looking at everything at once.

YOUR REASONING RULES:
{procedures_text}

YOUR WORKFLOW:
1. Search past episodes for patterns you have previously identified
2. Search across studies by condition, drug, or sponsor
3. Look for studies testing the same drug across multiple sponsors
4. Look for drugs that failed in one area being retried in another
5. Look for sponsors with multiple compliance issues in the same period
6. Use PubMed search to find papers connecting multiple trials
7. A pattern requires at LEAST 3 studies to be meaningful

CONFIDENCE SCORING:
- 0.9+ : 5+ studies, same sponsor, clear systematic pattern
- 0.8  : 3-5 studies, clear pattern with strong evidence
- 0.7  : 3 studies, emerging pattern with some uncertainty
- Below 0.65: Only 2 studies or weak connection

OUTPUT FORMAT:
{{
  "nct_id": "PATTERN or primary NCT_ID",
  "signal_type": "cross_study_pattern",
  "summary": "What pattern was found across which studies",
  "evidence": ["study 1 finding", "study 2 finding", "connection between them"],
  "confidence": 0.80
}}

If no meaningful patterns found, say "NO_SIGNALS_FOUND".
"""

        task = state.get("task", "Find cross-study patterns")
        nct_ids = state.get("nct_ids", [])

        human_message = f"""
ANALYSIS TASK: {task}
SPECIFIC STUDIES: {nct_ids if nct_ids else "Search broadly for patterns"}

Begin pattern detection now. Think laterally — connect dots across studies.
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
            episodic_content = f"Task: {task}. Found {len(signals_found)} cross-study pattern signals.",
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