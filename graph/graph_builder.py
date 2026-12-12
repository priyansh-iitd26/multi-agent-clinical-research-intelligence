# wires all agents into a LangGraph StateGraph.
# defines which agents run and how state flows between them.

from langgraph.graph import StateGraph, START, END

from graph.state import GraphState

from agents.supervisor import (
    supervisor_route,
    supervisor_compile,
)

from agents.broken_promises_agent import broken_promises_node
from agents.missing_results_agent import missing_results_node
from agents.track_record_agent import track_record_node
from agents.pattern_finder_agent import pattern_finder_node
from agents.side_effect_agent import side_effect_node
from agents.timeline_agent import timeline_node

from config.logging_config import setup_logging

logger = setup_logging(__name__)

# agent name -> graph node mapping

AGENT_NODE_MAP = {
    "broken_promises_agent": "broken_promises",
    "missing_results_agent": "missing_results",
    "track_record_agent": "track_record",
    "pattern_finder_agent": "pattern_finder",
    "side_effect_agent": "side_effect",
    "timeline_agent": "timeline",
}

# conditional routing function

def route_selected_agents(state: GraphState) -> list[str]:
    """
    determines which specialist agents should execute

    if target_agents is provided, only those agents execute
    if target_agents is empty or absent, all six agents execute
    """

    selected = state.get("target_agents") or list(AGENT_NODE_MAP.keys())

    # validate input
    if isinstance(selected, str) or not isinstance(selected, (list, tuple)):
        raise TypeError(
            "target_agents must be a list or tuple of agent names."
        )

    # remove duplicate agent names while preserving order
    selected = list(dict.fromkeys(selected))

    # validate agent names
    unknown = set(selected) - set(AGENT_NODE_MAP.keys())

    if unknown:
        raise ValueError(
            f"Unknown target agents: {sorted(unknown)}"
        )

    selected_nodes = [
        AGENT_NODE_MAP[agent_name]
        for agent_name in selected
    ]

    logger.info(
        f"Routing to selected agents: {selected_nodes}"
    )

    return selected_nodes


# building the graph

def build_graph():
    """
    builds and compiles the complete agent graph

    workflow:

        START
          |
          v
    supervisor_route
          |
          v
    Conditional agent routing
          |
          +------> Selected specialist agents (parallel)
          |
          v
    supervisor_compile
          |
          v
         END
    """

    logger.info("Building the agent graph...")

    workflow = StateGraph(GraphState)

    # supervisor routing node

    workflow.add_node(
        "supervisor_route",
        supervisor_route
    )

    # six specialist nodes

    workflow.add_node(
        "broken_promises",
        broken_promises_node
    )

    workflow.add_node(
        "missing_results",
        missing_results_node
    )

    workflow.add_node(
        "track_record",
        track_record_node
    )

    workflow.add_node(
        "pattern_finder",
        pattern_finder_node
    )

    workflow.add_node(
        "side_effect",
        side_effect_node
    )

    workflow.add_node(
        "timeline",
        timeline_node
    )

    # supervisor compilation node

    # defer=True ensures that supervisor_compile
    # waits until the selected agent branches finish

    workflow.add_node(
        "supervisor_compile",
        supervisor_compile,
        defer=True
    )

    # defining graph edges

    # START -> supervisor_route

    workflow.add_edge(
        START,
        "supervisor_route"
    )

    # conditional routing to selected agents

    workflow.add_conditional_edges(
        "supervisor_route",
        route_selected_agents,
        path_map={
            node: node
            for node in AGENT_NODE_MAP.values()
        }
    )

    # specialist agents -> supervisor_compile

    # these are individual edges, not a fixed six-agent barrier

    # because supervisor_compile is deferred, it
    # executes after all selected branches finish

    for agent_node in AGENT_NODE_MAP.values():

        workflow.add_edge(
            agent_node,
            "supervisor_compile"
        )

    # supervisor_compile -> END

    workflow.add_edge(
        "supervisor_compile",
        END
    )

    # compile graph

    compiled = workflow.compile()

    logger.info(
        f"Graph compiled successfully! | "
        f"nodes = {len(AGENT_NODE_MAP) + 2}"
    )

    return compiled


# build graph once at module import time

graph = build_graph()