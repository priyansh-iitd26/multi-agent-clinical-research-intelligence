# unit testing side_effect_agent in isolation

# this agent hunts for discrepancies between official sponsor filings
# and `independent` peer-reviewed research papers

import pytest
import json
from unittest.mock import patch, AsyncMock, MagicMock

from graph.state import GraphState, SignalOutput
from agents.side_effect_agent import side_effect_node
from tools.tool_execution import ToolExecutionError

@pytest.fixture
def mock_llm():
    with patch("agents.side_effect_agent._llm") as mock:
        mock.ainvoke = AsyncMock()
        yield mock

@pytest.fixture
def mock_procedural_store():
    with patch("agents.side_effect_agent._procedural") as mock:
        mock.get_procedures = AsyncMock(return_value=[
            "Prioritize patient safety - when in doubt, flag it",
            "Look for hospitalizations mentioned in papers but not in filings"
        ])
        yield mock

@pytest.fixture
def mock_episodic_store():
    with patch("agents.side_effect_agent._episodic") as mock:
        mock.save_episode = AsyncMock()
        yield mock

@pytest.fixture
def base_state():
    return {
        "task": "Find safety gaps for NCT00000000",
        "nct_ids": ["NCT00000000"],
        "signals": [],
        "agents_activated": [],
        "error_log": []
    }

@pytest.mark.asyncio
async def test_side_effect_no_signals(base_state, mock_llm, mock_procedural_store, mock_episodic_store):
    """
    tests the path where official filings and papers are in agreement
    """
    
    mock_response = MagicMock()
    mock_response.content = "NO_SIGNALS_FOUND"
    mock_response.tool_calls = []
    mock_llm.ainvoke.return_value = mock_response

    result = await side_effect_node(base_state)

    mock_llm.ainvoke.assert_called_once()
    mock_episodic_store.save_episode.assert_awaited_once()
    assert "side_effect_agent" in result["agents_activated"]
    assert len(result["signals"]) == 0

@pytest.mark.asyncio
async def test_side_effect_detects_safety_gap(base_state, mock_llm, mock_procedural_store, mock_episodic_store):
    """
    tests parsing of a high-confidence safety gap signal by side_effect_agent
    """
    
    signal_json = {
        "nct_id": "NCT00000000",
        "signal_type": "safety_gap",
        "summary": "Filing claims no SAEs, but paper reports 2 cardiac arrests",
        "evidence": ["Filing: 'No serious adverse events'", "Paper: 'Two patients suffered MI'"],
        "confidence": 0.95
    }

    mock_response = MagicMock()
    mock_response.content = f"Safety gap detected: {json.dumps(signal_json)}"
    mock_response.tool_calls = []
    mock_llm.ainvoke.return_value = mock_response

    result = await side_effect_node(base_state)

    assert len(result["signals"]) == 1
    assert result["signals"][0]["confidence"] == 0.95
    assert result["signals"][0]["signal_type"] == "safety_gap"

@pytest.mark.asyncio
async def test_side_effect_comprehensive_tool_loop(base_state, mock_llm, mock_procedural_store, mock_episodic_store):
    """
    tests the critical safety-check reasoning chain:
    check episodes -> fetch study -> compare filing vs papers -> generate signal
    """

    # sequence of LLM tool requests
    tool_calls = [
        {
            "name": "search_past_episodes",
            "args": {
                "query": "safety gaps",
                "agent_name": "side_effect_agent"
            }
        },
        {
            "name": "fetch_study_details",
            "args": {
                "nct_id": "NCT00000000"
            }
        },
        {
            "name": "compare_filing_vs_papers",
            "args": {
                "nct_id": "NCT00000000",
                "filing_summary": "Official filing reports no serious adverse events."
            }
        }
    ]

    # add unique IDs and types to all tool calls
    for i, call in enumerate(tool_calls, start=1):
        call["id"] = f"call_side_effect_{i}"
        call["type"] = "tool_call"

    # creating successive LLM responses
    responses = []

    for call in tool_calls:
        responses.append(
            MagicMock(
                content=f"Requesting {call['name']}...",
                tool_calls=[call]
            )
        )

    # final signal
    sig = {
        "nct_id": "NCT00000000",
        "signal_type": "safety_gap",
        "summary": "Discrepancy found",
        "evidence": [],
        "confidence": 0.8
    }

    responses.append(
        MagicMock(
            content=f"Analysis complete: {json.dumps(sig)}",
            tool_calls=[]
        )
    )

    mock_llm.ainvoke.side_effect = responses

    with patch("agents.side_effect_agent._execute_tool", new_callable=AsyncMock) as mock_execute:

        mock_execute.side_effect = [
            '{"episodes": []}',
            '{"study_details": "..."}',
            '{"gap_detected": true, "filing": "No SAEs", "papers": "3 Hospitalizations"}'
        ]

        result = await side_effect_node(base_state)

    # verify all tools were executed
    assert mock_execute.await_count == 3

    # verify the LLM completed all four iterations
    assert mock_llm.ainvoke.await_count == 4

    # verify tool execution order
    called_tool_names = [
        call.args[0]["name"]
        for call in mock_execute.call_args_list
    ]

    assert called_tool_names == [
        "search_past_episodes",
        "fetch_study_details",
        "compare_filing_vs_papers"
    ]

    # verify generated signal
    assert len(result["signals"]) == 1
    assert result["signals"][0]["signal_type"] == "safety_gap"
    assert result["signals"][0]["confidence"] == 0.8

    # verify successful completion
    assert "agent_failures" not in result
    assert result["agents_activated"] == ["side_effect_agent"]

    mock_episodic_store.save_episode.assert_awaited_once()


@pytest.mark.asyncio
async def test_side_effect_malformed_json(base_state, mock_llm, mock_procedural_store, mock_episodic_store):
    """
    tests that malformed final responses are not
    incorrectly treated as completed investigations
    """
    
    mock_response = MagicMock()
    mock_response.content = "Violation: { nct_id: 'NCT123', confidence: 0.7 [MALFORMED]"
    mock_response.tool_calls = []
    mock_llm.ainvoke.return_value = mock_response

    result = await side_effect_node(base_state)

    # no valid signals should be generated
    assert result["signals"] == []

    # malformed output should mark the agent as failed
    assert result["agent_failures"] == ["side_effect_agent"]
    assert any(
        "neither a valid signal" in error
        for error in result["error_log"]
    )

    # incomplete investigation must not be saved as no_signal
    mock_episodic_store.save_episode.assert_not_awaited()


@pytest.mark.asyncio
async def test_side_effect_tool_failure(base_state, mock_llm, mock_procedural_store, mock_episodic_store):
    """
    tests that side_effect_agent records tool failures
    instead of treating them as successful investigations
    """
    
    response1 = MagicMock(
        content="Checking papers...",
        tool_calls=[
            {
                "id": "call_compare_papers_1",
                "name": "compare_filing_vs_papers",
                "args": {
                    "nct_id": "NCT1",
                    "filing_summary": "Official filing reports no serious adverse events."
                },
                "type": "tool_call"
            }
        ]
    )

    mock_llm.ainvoke.return_value = response1

    with patch("agents.side_effect_agent._execute_tool", new_callable=AsyncMock) as mock_execute:

        mock_execute.side_effect = ToolExecutionError(
            "PubMed API Connection Failed!"
        )

        result = await side_effect_node(base_state)

    # verify that the tool was attempted
    mock_execute.assert_awaited_once()

    # LLM must not continue after tool failure
    assert mock_llm.ainvoke.await_count == 1

    # no signals should be generated
    assert result["signals"] == []

    # failure must be recorded
    assert result["agent_failures"] == ["side_effect_agent"]

    assert "PubMed API Connection Failed!" in (result["error_log"][0])

    # do not save an incomplete investigation as no_signal
    mock_episodic_store.save_episode.assert_not_awaited()

    assert result["agents_activated"] == ["side_effect_agent"]


@pytest.mark.asyncio
async def test_side_effect_critical_exception(base_state, mock_llm, mock_procedural_store, mock_episodic_store):
    """
    tests that top-level agent exceptions are caught
    and recorded in the graph state
    """

    mock_llm.ainvoke.side_effect = Exception("Asyncio Loop Error")

    result = await side_effect_node(base_state)

    # verify error logging
    assert any(
        "side_effect_agent" in err
        and "Asyncio Loop Error" in err
        for err in result["error_log"]
    )

    # verify agent failure tracking
    assert result["agent_failures"] == ["side_effect_agent"]

    # verify activation tracking
    assert result["agents_activated"] == ["side_effect_agent"]

    # no investigation was completed
    assert result["signals"] == []

    mock_episodic_store.save_episode.assert_not_awaited()