# unit testing timeline_agent in isolation

import pytest
import json
from unittest.mock import patch, AsyncMock, MagicMock

from graph.state import GraphState, SignalOutput
from agents.timeline_agent import timeline_node
from tools.tool_execution import ToolExecutionError

@pytest.fixture
def mock_llm():
    with patch("agents.timeline_agent._llm") as mock:
        mock.ainvoke = AsyncMock()
        yield mock

@pytest.fixture
def mock_procedural_store():
    with patch("agents.timeline_agent._procedural") as mock:
        mock.get_procedures = AsyncMock(return_value=["Flag silent delays > 180 days"])
        yield mock

@pytest.fixture
def mock_episodic_store():
    with patch("agents.timeline_agent._episodic") as mock:
        mock.save_episode = AsyncMock()
        yield mock

@pytest.fixture
def base_state():
    return {
        "task": "Detect silent delays for NCT00000000",
        "nct_ids": ["NCT00000000"],
        "signals": [],
        "agents_activated": [],
        "error_log": []
    }

@pytest.mark.asyncio
async def test_timeline_no_signals(base_state, mock_llm, mock_procedural_store, mock_episodic_store):
    mock_response = MagicMock(content="NO_SIGNALS_FOUND", tool_calls=[])
    mock_llm.ainvoke.return_value = mock_response
    
    result = await timeline_node(base_state)

    assert mock_llm.ainvoke.await_count == 1
    mock_episodic_store.save_episode.assert_awaited_once()

    assert result["signals"] == []
    assert len(result["signals"]) == 0
    assert result["agents_activated"] == ["timeline_agent"]
    assert "agent_failures" not in result


@pytest.mark.asyncio
async def test_timeline_detects_silent_delay(base_state, mock_llm, mock_procedural_store, mock_episodic_store):
    """
    tests the chain: fetch details -> get amendments (empty) -> signal
    """
    
    # iteration 1: fetch study details
    res1 = MagicMock(
        content="Fetching details...",
        tool_calls=[{
            "id": "call_fetch_details_1",
            "name": "fetch_study_details",
            "args": {
                "nct_id": "NCT00000000"
            },
            "type": "tool_call"
        }]
    )

    # iteration 2: check amendments
    res2 = MagicMock(
        content="Checking amendments...",
        tool_calls=[{
            "id": "call_get_amendments_1",
            "name": "get_study_amendments",
            "args": {
                "nct_id": "NCT00000000"
            },
            "type": "tool_call"
        }]
    )

    # iteration 3: generate final signal
    sig = {
        "nct_id": "NCT00000000",
        "signal_type": "timeline_delay",
        "summary": "Silent delay of 24 months",
        "evidence": [
            "Completion date: 2021-01-01",
            "No amendments found"
        ],
        "confidence": 0.9
    }

    res3 = MagicMock(
        content=f"Found violation: {json.dumps(sig)}",
        tool_calls=[]
    )

    mock_llm.ainvoke.side_effect = [res1, res2, res3]

    with patch("agents.timeline_agent._execute_tool", new_callable=AsyncMock) as mock_execute:

        mock_execute.side_effect = [
            '{"completion_date": "2021-01-01", "status": "COMPLETED"}',
            '{"amendments": []}'
        ]

        result = await timeline_node(base_state)

    # verify both tools were executed
    assert mock_execute.await_count == 2

    # verify the LLM completed three iterations
    assert mock_llm.ainvoke.await_count == 3

    # verify tool execution order
    called_tool_names = [
        call.args[0]["name"]
        for call in mock_execute.call_args_list
    ]

    assert called_tool_names == ["fetch_study_details", "get_study_amendments"]

    # verify generated signal
    assert len(result["signals"]) == 1
    assert result["signals"][0]["signal_type"] == "timeline_delay"
    assert result["signals"][0]["confidence"] == 0.9
    assert "agent_failures" not in result
    assert result["agents_activated"] == ["timeline_agent"]

    mock_episodic_store.save_episode.assert_awaited_once()


@pytest.mark.asyncio
async def test_timeline_ignores_disclosed_delay(base_state, mock_llm, mock_procedural_store, mock_episodic_store):
    """
    tests that an amendment prevents a signal from being generated
    """
    
    res1 = MagicMock(
        content="Checking amendments...",
        tool_calls=[{
            "id": "call_get_amendments_1",
            "name": "get_study_amendments",
            "args": {
                "nct_id": "NCT00000000"
            },
            "type": "tool_call"
        }]
    )

    res2 = MagicMock(
        content="NO_SIGNALS_FOUND",
        tool_calls=[]
    )

    mock_llm.ainvoke.side_effect = [res1, res2]

    with patch("agents.timeline_agent._execute_tool", new_callable=AsyncMock) as mock_execute:

        mock_execute.return_value = (
            '{"amendments": [{"date": "2022-01-01", '
            '"reason": "COVID-19"}]}'
        )

        result = await timeline_node(base_state)

    # verify tool execution
    mock_execute.assert_awaited_once()

    # verify LLM completed the investigation
    assert mock_llm.ainvoke.await_count == 2

    # no suspicious signal should be generated
    assert result["signals"] == []
    assert "agent_failures" not in result
    assert result["agents_activated"] == ["timeline_agent"]

    mock_episodic_store.save_episode.assert_awaited_once()

@pytest.mark.asyncio
async def test_timeline_error_handling(base_state, mock_llm, mock_procedural_store, mock_episodic_store):
    """
    tests that top-level LLM exceptions are caught
    and recorded in graph state
    """
    
    mock_llm.ainvoke.side_effect = Exception(
        "Timeline LLM Error"
    )

    result = await timeline_node(base_state)

    # verify error logging
    assert any(
        "timeline_agent" in err
        and "Timeline LLM Error" in err
        for err in result["error_log"]
    )

    # verify agent failure tracking
    assert result["agent_failures"] == ["timeline_agent"]

    # verify agent activation
    assert result["agents_activated"] == ["timeline_agent"]
    assert result["signals"] == []

    # an unsuccessful investigation must not be saved
    mock_episodic_store.save_episode.assert_not_awaited()


@pytest.mark.asyncio
async def test_timeline_tool_failure(base_state, mock_llm, mock_procedural_store, mock_episodic_store):
    """
    tests that a failed clinical API call marks the
    timeline investigation as incomplete
    """

    response1 = MagicMock(
        content="Fetching study details...",
        tool_calls=[{
            "id": "call_fetch_details_1",
            "name": "fetch_study_details",
            "args": {
                "nct_id": "NCT00000000"
            },
            "type": "tool_call"
        }]
    )

    mock_llm.ainvoke.return_value = response1

    with patch("agents.timeline_agent._execute_tool", new_callable=AsyncMock) as mock_execute:

        mock_execute.side_effect = ToolExecutionError(
            "ClinicalTrials.gov API timeout"
        )

        result = await timeline_node(base_state)

    # tool was attempted
    mock_execute.assert_awaited_once()

    # LLM should not continue after failure
    assert mock_llm.ainvoke.await_count == 1

    # no signals should be generated
    assert result["signals"] == []

    # agent failure must be recorded
    assert result["agent_failures"] == ["timeline_agent"]
    assert "ClinicalTrials.gov API timeout" in (
        result["error_log"][0]
    )

    # no no_signal episode should be saved
    mock_episodic_store.save_episode.assert_not_awaited()