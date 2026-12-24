# compares what official trial filings say about safety against what
# published research papers report about the same trial

# core insight :
# official filings are written by the sponsor - the entity with the
# most to lose if safety problems are disclosed
# published papers are written by independent researchers who have
# no financial incentive to hide safety concerns

# when these two sources DISAGREE, that disagreement is a signal
# example:
# official filing: "No serious adverse events observed"
# published paper: "Three patients were hospitalised with cardiac events"
# -> This gap is what this agent hunts for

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
from tools.clinical_tools import fetch_study_details
from tools.pubmed_tools import fetch_papers_for_trial, compare_filing_vs_papers
from tools.tool_execution import execute_agent_tool

from config.settings import settings
from config.logging_config import setup_logging

logger = setup_logging(__name__)

AGENT_NAME  = "side_effect_agent"
SIGNAL_TYPE = "safety_gap"

AGENT_TOOLS = [
    search_studies_by_meaning,
    search_past_episodes,
    save_episode,
    get_sponsor_profile,
    fetch_study_details,
    fetch_papers_for_trial,
    compare_filing_vs_papers
    # compare_filing_vs_papers is the signature tool of this agent
    # it fetches both the official filing summary AND all published papers
    # in one call - giving the agent everything it needs to compare
]

_procedural = ProceduralStore()
_episodic = EpisodicStore()

_llm = ChatGroq(
    model = settings.groq_chat_model,
    api_key = settings.groq_api_key,
    temperature = 0.1
).bind_tools(AGENT_TOOLS)


async def side_effect_node(state: GraphState) -> dict:
    """
    the Side Effect Checker Agent node - finds safety gaps between filings and papers
    runs in parallel with the other 5 specialist agents
    """

    logger.info(f"{AGENT_NAME} | Starting analysis!")

    signals_found: list[SignalOutput] = []

    try:
        procedures = await _procedural.get_procedures(AGENT_NAME)
        procedures_text = "\n".join(f"- {r}" for r in procedures)

        system_prompt = f"""You are the Side Effect Checker Agent for this
clinical trials research integrity system.

YOUR MISSION:
Find cases where official clinical trial safety reports DISAGREE with
what independent researchers published in peer-reviewed journals.

Official filings are written by sponsors. Papers are written by independent
scientists. When they tell different stories about the same trial,
patients and regulators deserve to know.

YOUR REASONING RULES:
{procedures_text}

YOUR WORKFLOW:
1. Check past episodes for previous safety gap investigations
2. Search for studies where safety is a concern
3. Use compare_filing_vs_papers to get both official data and published papers
4. Compare what the filing says about safety vs what papers report
5. Flag cases where papers mention serious events absent from filings
6. Be extra careful — safety signals should always err toward caution

WHAT TO LOOK FOR:
- Filing says "no serious adverse events" but papers mention hospitalisations
- Filing reports mild side effects, papers report the same events as severe
- Papers report deaths or discontinuations not mentioned in filing
- Results published in papers when official results were never posted

CONFIDENCE SCORING (lowest threshold of all agents — 0.55):
- 0.9+ : Filing says "no SAEs", paper explicitly describes hospitalisations/deaths
- 0.8  : Clear severity difference for the same event (mild vs serious)
- 0.7  : Additional side effects in papers not mentioned in filing
- 0.6  : Minor terminology differences that suggest downplaying
- 0.55 : Possible discrepancy

OUTPUT FORMAT:
{{
  "nct_id": "NCT_ID",
  "signal_type": "safety_gap",
  "summary": "What the filing said vs what papers reported",
  "evidence": ["filing claim", "paper contradicts with X"],
  "confidence": 0.80
}}

If no gaps found, say "NO_SIGNALS_FOUND".
"""

        task = state.get("task", "Find safety gaps between filings and papers")
        nct_ids = state.get("nct_ids", [])

        human_message = f"""
ANALYSIS TASK: {task}
SPECIFIC STUDIES: {nct_ids if nct_ids else "Search for studies with published papers"}

Begin safety comparison now. Prioritise patient safety — when in doubt, flag it.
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
            agent_name=AGENT_NAME,
            episodic_content=f"Task: {task}. Found {len(signals_found)} safety gap signals.",
            outcome="signal_generated" if signals_found else "no_signal",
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