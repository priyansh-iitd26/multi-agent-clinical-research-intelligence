# the supervisor is the orchestrator of the entire agent graph
# it has only two jobs ->

# job 1 -> ROUTE (supervisor_route) :
# read the incoming task, prepare the shared state, and hand off
# to all six specialist agents simultaneously

# job 2 -> COMPILE (supervisor_compile) :
# after all six specialists finish, read every signal they found,
# rank them by priority, and write one final intelligence brief

# what the supervisor agent does not do ->
# the supervisor does NOT analyse any studies itself
# it does NOT call any tools
# it does NOT search the database
# its only job is coordination - routing work and compiling output
# this separation keeps each component focused and testable

import uuid

# from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

from graph.state import GraphState, SignalOutput

from config.settings import settings
from config.logging_config import setup_logging

logger = setup_logging(__name__)

# llm instance
llm = ChatGroq(
    model = settings.groq_chat_model,
    api_key = settings.groq_api_key,
    temperature = 0
)


# function 1: supervisor_route

# this is the FIRST node in the LangGraph graph
# it runs before any specialist agent
# its job is to initialize the run and prepare state for the specialists

async def supervisor_route(state: GraphState) -> dict:
    """
    the entry point of every analysis run

    1. generates a unique run ID for this analysis session
    2. logs what task is being investigated
    3. returns an updated state that all specialists will receive

    the supervisor does NOT need to read the task and decide which
    specialists to activate - we always run ALL six specialists in
    parallel for every task. This is by design:
    - different agents may find different signals in the same task
    - running all six takes the same time as running one (parallel)
    - we never miss a signal type by selectively routing

    every LangGraph node must:
    - accept: the current GraphState
    - return: a dict of ONLY the fields that changed

    LangGraph automatically merges the returned dict into the full state

    args:
        state: the current GraphState

    returns:
        dict with updated run_id, agents_activated, and signals fields
    """

    run_id = str(uuid.uuid4())

    logger.info(
        f"Supervisor routing! | "
        f"run_id = {run_id} | "
        f"task = '{state.get('task', '')[:80]}'"
        # state.get('task', '') safely reads the task from state
    )

    return {
        "run_id": run_id,

        "agents_activated": [],
        # starting with empty list - each specialist agent will add its name
        # to this list when it runs 
        # by the end, this list shows exactly which agents were activated

        "signals": [],
        # starting with empty signals list - each specialist appends
        # its found signals to this list
        # because GraphState uses add_messages pattern for signals,
        # LangGraph merges, rather than replaces

        "run_complete": False,
        # False => run is in progress
        # supervisor_compile sets this to True when done

        "error_log": [],
        # empty error log at start - agents write errors here
        # if something goes wrong during their run

        "agent_failures": []
    }


# function 2: supervisor_compile

# this is the LAST node before END in the LangGraph graph
# it runs after all six specialists have finished
# its job is to read every signal and write the final brief

async def supervisor_compile(state: GraphState) -> dict:
    """
    reads all agent signals and compiles the final intelligence brief

    determine whether the investigation completed successfully, completed
    with findings, or was incomplete due to failures
    """

    signals = state.get("signals", [])
    agents_activated = list(dict.fromkeys(state.get("agents_activated", [])))
    agent_failures = list(dict.fromkeys(state.get("agent_failures", [])))
    error_log = state.get("error_log", [])
    task = state.get("task", "")

    logger.info(
        f"Supervisor compiling brief! | "
        f"num_signals = {len(signals)} | "
        f"num_agents_activated = {len(agents_activated)} | "
        f"num_agent_failures = {len(agent_failures)}"
    )

    # determine execution status
    activated_set = set(agents_activated)
    failed_set = set(agent_failures)

    if failed_set:

        if(activated_set and activated_set.issubset(failed_set)):
            execution_status = "failed"
        else:
            execution_status = "inconclusive"

    elif error_log:
        execution_status = "inconclusive"

    elif signals:
        execution_status = "completed_with_signals"

    else:
        execution_status = "completed_no_signals"

    logger.info(f"Execution status = {execution_status}")

    # signal review statistics
    high_confidence_signals = [
        s for s in signals
        if s.get("confidence", 0) >= 0.6
    ]

    review_signals = [
        s for s in signals
        if s.get("confidence", 0) < 0.6
    ]

    if execution_status == "completed_no_signals":

        final_brief = (
            "**EXECUTIVE SUMMARY:** Analysis complete. "
            "No significant research integrity signals "
            "were detected for the specified task and study set."
        )

        final_brief += "\n\n" + _pipeline_health_section(
            agents_activated,
            agent_failures,
            error_log
        )

        return {
            "final_brief": final_brief,
            "run_complete": True,
            "execution_status": execution_status,
            "total_signals": 0,
            "signals_requiring_review": 0
        }

    if not signals:

        final_brief = _fallback_brief(
            signals=signals,
            agents_activated=agents_activated,
            task=task,
            execution_status=execution_status,
            agent_failures=agent_failures,
            error_log=error_log
        )

        return {
            "final_brief": final_brief,
            "run_complete": True,
            "execution_status": execution_status,
            "total_signals": 0,
            "signals_requiring_review": 0
        }

    signals_text = _format_signals_for_llm(signals)

    system_prompt = """
You are the Chief Intelligence Officer of this clinical
trial research integrity system.

Your job is to compile an executive intelligence brief
from the signals generated by the specialist agents.

BRIEF FORMAT:

1. EXECUTIVE SUMMARY
   - Summarize the most important findings.
   - Clearly distinguish confirmed findings from uncertain ones.

2. SIGNALS BY PRIORITY
   - What was found.
   - Why it matters.
   - What action should be taken.

3. SIGNALS REQUIRING HUMAN REVIEW
   - Identify low-confidence signals.

IMPORTANT:

The investigation may be partially completed.

Do not describe an investigation as fully successful
when its execution status is inconclusive or failed.

Do not invent findings or evidence.

A verified PIPELINE HEALTH section will be appended
to your brief automatically.

TONE:
Professional, factual, and actionable.
"""

    human_prompt = f"""
ANALYSIS TASK:
{task}

EXECUTION STATUS:
{execution_status}

SIGNALS FOUND:
{signals_text}

HIGH-CONFIDENCE SIGNALS:
{len(high_confidence_signals)}

SIGNALS REQUIRING REVIEW:
{len(review_signals)}

AGENTS ACTIVATED:
{agents_activated}

AGENTS THAT FAILED:
{agent_failures}

PIPELINE ERRORS:
{error_log}

Compile the final intelligence brief.
Be transparent about incomplete investigation results.
"""

    try:

        # generating brief with LLM assistance
        response = await llm.ainvoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_prompt)
            ]
        )

        final_brief = str(response.content)

        final_brief += "\n\n" + _pipeline_health_section(
            agents_activated,
            agent_failures,
            error_log
        )

        logger.info(
            f"Brief compiled successfully | "
            f"signals = {len(signals)}"
        )

        return {
            "final_brief": final_brief,
            "run_complete": True,
            "execution_status": execution_status,
            "total_signals": len(signals),
            "signals_requiring_review": len(review_signals)
        }

    except Exception as e:

        logger.exception(
            f"LLM brief compilation failed: {e}"
        )

        compile_error = (
            f"supervisor_compile: "
            f"LLM brief compilation failed: {str(e)}"
        )

        updated_errors = error_log + [compile_error]

        final_brief = _fallback_brief(
            signals=signals,
            agents_activated=agents_activated,
            task=task,
            execution_status=execution_status,
            agent_failures=agent_failures,
            error_log=updated_errors
        )

        return {
            "final_brief": final_brief,
            "run_complete": True,
            "execution_status": execution_status,
            "total_signals": len(signals),
            "signals_requiring_review": len(review_signals),
            "error_log": [compile_error]
        }

def _format_signals_for_llm(signals: list[SignalOutput]) -> str:
    """
    convert generated signals into structured, readable text
    before passing them to the supervisor LLM

    includes the agent, signal type, NCT ID, confidence,
    summary, and supporting evidence
    """

    if not signals:
        return "No signals generated."

    lines = []

    for i, signal in enumerate(signals, start=1):

        lines.append(f"SIGNAL {i}:")

        lines.append(
            f"Agent: {signal.get('agent', 'unknown')}"
        )

        lines.append(
            f"Signal Type: {signal.get('signal_type', 'unknown')}"
        )

        lines.append(
            f"NCT ID: {signal.get('nct_id', 'N/A')}"
        )

        lines.append(
            f"Confidence: {float(signal.get('confidence', 0.0)):.2f}"
        )

        lines.append(
            f"Summary: {signal.get('summary', '')}"
        )

        # include evidence supporting the signal
        evidence = signal.get("evidence", [])

        if evidence:

            lines.append("Evidence:")

            if isinstance(evidence, list):
                for item in evidence:
                    lines.append(f"- {item}")
            else:
                lines.append(f"- {evidence}")

        else:
            lines.append("Evidence: Not provided.")

        lines.append("")

    return "\n".join(lines)

def _pipeline_health_section(
    agents_activated: list,
    agent_failures: list,
    error_log: list
) -> str:
    """
    generate a deterministic pipeline-health section.

    this is deliberately not LLM-generated because execution
    failures must be reported exactly as recorded
    """

    lines = [
        "**PIPELINE HEALTH:**",
        "",
        f"Agents activated: {len(agents_activated)}",
        f"Agent failures: {len(agent_failures)}"
    ]

    if agent_failures:

        lines.append(
            "Failed agents: " + ", ".join(agent_failures)
        )

    else:

        lines.append("Failed agents: None")

    if error_log:

        lines.append("")
        lines.append("Pipeline errors:")

        for error in error_log:
            lines.append(f"- {error}")

    else:

        lines.append("Pipeline errors: None")

    return "\n".join(lines)


def _fallback_brief(
    signals: list,
    agents_activated: list,
    task: str,
    execution_status: str,
    agent_failures: list,
    error_log: list
) -> str:
    """
    generate a factual brief without LLM assistance.
    """

    if execution_status == "failed":

        summary = (
            "The investigation could not be completed. "
            "All activated agents failed."
        )

    elif execution_status == "inconclusive":

        summary = (
            "The investigation produced incomplete results. "
            "At least one agent or pipeline operation failed. "
            "The absence of findings must not be interpreted "
            "as evidence that no integrity issues exist."
        )

    elif execution_status == "completed_no_signals":

        summary = (
            "Analysis completed successfully. "
            "No significant research integrity signals were detected."
        )

    else:

        summary = (
            f"Analysis completed with {len(signals)} signal(s)."
        )

    lines = [
        "**EXECUTIVE SUMMARY:**",
        summary,
        "",
        f"**ANALYSIS TASK:** {task}",
        "",
        "**SIGNALS:**"
    ]

    if signals:

        for i, signal in enumerate(signals, start=1):

            lines.append(
                f"{i}. {signal.get('nct_id', 'Unknown')} - "
                f"{signal.get('signal_type', 'Unknown')}"
            )

            lines.append(
                f"   Summary: {signal.get('summary', '')}"
            )

            lines.append(
                f"   Confidence: "
                f"{signal.get('confidence', 0.0):.2f}"
            )

    else:

        lines.append("No signals were generated.")

    lines.append("")
    lines.append(
        f"Execution status: {execution_status}"
    )

    lines.append("")
    lines.append(
        _pipeline_health_section(
            agents_activated,
            agent_failures,
            error_log
        )
    )

    lines.append("")
    lines.append(
        "*This brief was generated without LLM assistance "
        "or because the investigation was incomplete. "
        "Review pipeline errors before interpreting the findings.*"
    )

    return "\n".join(lines)