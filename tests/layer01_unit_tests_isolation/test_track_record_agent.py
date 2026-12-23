# unit testing track_record_agent in isolation

# 'macro' agent
    # doesn't look at one trial; it looks at the sponsor's global behavior
    # using `get_low_credibility_sponsors`

import pytest
import json
from unittest.mock import patch, AsyncMock, MagicMock

from graph.state import GraphState, SignalOutput
from agents.track_record_agent import track_record_node
from tools.tool_execution import ToolExecutionError

@pytest.fixture
def mock_llm():
    with patch("agents.track_record_agent._llm") as mock:
        mock.ainvoke = AsyncMock()
        yield mock

@pytest.fixture
def mock_procedural_store():
    with patch("agents.track_record_agent._procedural") as mock:
        mock.get_procedures = AsyncMock(return_value=["Evaluate systemic patterns"])
        yield mock

@pytest.fixture
def mock_episodic_store():
    with patch("agents.track_record_agent._episodic") as mock:
        mock.save_episode = AsyncMock()
        yield mock

@pytest.fixture
def base_state():
    return {
        "task": "Evaluate sponsor credibility",
        "nct_ids": [],
        "signals": [],
        "agents_activated": [],
        "error_log": []
    }

@pytest.mark.asyncio
async def test_track_record_no_low_credibility(base_state, mock_llm, mock_procedural_store, mock_episodic_store):
    """
    tests the path where get_low_credibility_sponsors
    returns no sponsors below the credibility threshold
    """

    # iteration 1: search for low-credibility sponsors
    response1 = MagicMock(
        content="Checking sponsor credibility...",
        tool_calls=[{
            "id": "call_low_credibility_1",
            "name": "get_low_credibility_sponsors",
            "args": {
                "threshold": 0.6,
                "min_studies": 3
            },
            "type": "tool_call"
        }]
    )

    # iteration 2: no sponsors found, so no signals
    response2 = MagicMock(
        content="NO_SIGNALS_FOUND",
        tool_calls=[]
    )

    mock_llm.ainvoke.side_effect = [response1, response2]
    
    with patch("agents.track_record_agent._execute_tool", new_callable=AsyncMock) as mock_execute:

        mock_execute.return_value = json.dumps({
            "sponsors": [],
            "message": "No sponsors found below credibility threshold."
        })

        result = await track_record_node(base_state)

    # verify tool execution
    mock_execute.assert_awaited_once()
    called_tool = mock_execute.call_args.args[0]
    assert called_tool["name"] == "get_low_credibility_sponsors"

    # verify reasoning loop
    assert mock_llm.ainvoke.await_count == 2

    # no signals should be generated
    assert result["signals"] == []

    # the investigation completed successfully
    assert "agent_failures" not in result
    assert result["agents_activated"] == ["track_record_agent"]

    mock_episodic_store.save_episode.assert_awaited_once()

@pytest.mark.asyncio
async def test_track_record_detects_systemic_failure(base_state, mock_llm, mock_procedural_store, mock_episodic_store):
    """
    tests the loop: find low credibility -> get profile -> signal
    """
    
    # turn 1: find sponsors below the credibility threshold
    res1 = MagicMock(
        content="Finding problematic sponsors...",
        tool_calls=[{
            "id": "call_low_credibility_1",
            "name": "get_low_credibility_sponsors",
            "args": {
                "threshold": 0.6,
                "min_studies": 3
            },
            "type": "tool_call"
        }]
    )
    
    # turn 2: get specific profile for the worst one
    res2 = MagicMock(
        content="Getting profile for BadPharma...",
        tool_calls=[{
            "id": "call_sponsor_profile_1",
            "name": "get_sponsor_profile",
            "args": {
                "sponsor_name": "BadPharma"
            },
            "type": "tool_call"
        }]
    )
    
    # turn 3: signal
    sig = {"nct_id": "N/A", "signal_type": "low_credibility", "summary": "BadPharma: Credibility 0.3, 10 missing results", "evidence": ["10/12 studies missing results"], "confidence": 0.9}
    res3 = MagicMock(content=f"Pattern confirmed: {json.dumps(sig)}", tool_calls=[])

    mock_llm.ainvoke.side_effect = [res1, res2, res3]

    with patch("agents.track_record_agent._execute_tool", new_callable=AsyncMock) as mock_execute:
        mock_execute.side_effect = [
            '{"sponsors": [{"sponsor": "BadPharma", "credibility_score": 0.3}]}',
            '{"sponsor": "BadPharma", "total_studies": 12, "results_missing": 10}'
        ]

        result = await track_record_node(base_state)

    # verify all expected tool calls
    assert mock_execute.await_count == 2
    called_tool_names = [
        call.args[0]["name"]
        for call in mock_execute.call_args_list
    ]
    assert called_tool_names == ["get_low_credibility_sponsors", "get_sponsor_profile"]

    # verify the LLM interaction
    assert mock_llm.ainvoke.await_count == 3

    # verify signal generation
    assert len(result["signals"]) == 1
    assert result["signals"][0]["signal_type"] == "low_credibility"
    assert result["signals"][0]["confidence"] == 0.9

    # verify successful completion
    assert "agent_failures" not in result
    assert result["agents_activated"] == ["track_record_agent"]

    mock_episodic_store.save_episode.assert_awaited_once()

@pytest.mark.asyncio
async def test_track_record_malformed_json(base_state, mock_llm, mock_procedural_store, mock_episodic_store):
    """
    tests that malformed final responses are not
    treated as successfully completed investigations
    """

    mock_response = MagicMock(
        content="Pattern: { nct_id: 'N/A', confidence: 0.8 [BAD JSON]",
        tool_calls=[]
    )

    mock_llm.ainvoke.return_value = mock_response

    result = await track_record_node(base_state)

    # no valid signals
    assert result["signals"] == []

    # agent must be marked as failed
    assert result["agent_failures"] == ["track_record_agent"]
    assert any(
        "neither a valid signal" in error
        for error in result["error_log"]
    )

    # no successful no_signal episode
    mock_episodic_store.save_episode.assert_not_awaited()

@pytest.mark.asyncio
async def test_track_record_critical_error(base_state, mock_llm, mock_procedural_store, mock_episodic_store):
    """
    tests that top-level exceptions are captured
    and recorded in the graph state
    """

    mock_llm.ainvoke.side_effect = Exception(
        "DB Connection Error!"
    )

    result = await track_record_node(base_state)

    # verify error logging
    assert any(
        "track_record_agent" in error
        and "DB Connection Error!" in error
        for error in result["error_log"]
    )

    # verify failure tracking
    assert result["agent_failures"] == ["track_record_agent"]
    assert result["agents_activated"] == ["track_record_agent"]
    assert result["signals"] == []

    # don't save an incomplete investigation
    mock_episodic_store.save_episode.assert_not_awaited()

@pytest.mark.asyncio
async def test_track_record_tool_failure(base_state, mock_llm, mock_procedural_store, mock_episodic_store):
    """
    tests that a failed sponsor credibility lookup
    marks the investigation as unsuccessful
    """

    response1 = MagicMock(
        content="Checking sponsor credibility...",
        tool_calls=[{
            "id": "call_low_credibility_1",
            "name": "get_low_credibility_sponsors",
            "args": {
                "threshold": 0.6,
                "min_studies": 3
            },
            "type": "tool_call"
        }]
    )

    mock_llm.ainvoke.return_value = response1

    with patch(
        "agents.track_record_agent._execute_tool", new_callable=AsyncMock) as mock_execute:

        mock_execute.side_effect = ToolExecutionError(
            "Sponsor database connection failed!"
        )

        result = await track_record_node(base_state)

    # verify tool was attempted
    mock_execute.assert_awaited_once()

    # LLM must not continue after the failure
    assert mock_llm.ainvoke.await_count == 1

    # no signals should be generated
    assert result["signals"] == []

    # failure must be recorded
    assert result["agent_failures"] == ["track_record_agent"]
    assert "Sponsor database connection failed!" in (
        result["error_log"][0]
    )

    # don't save a no_signal episode
    mock_episodic_store.save_episode.assert_not_awaited()

@pytest.mark.asyncio
async def test_track_record_iteration_limit_failure(base_state, mock_llm, mock_procedural_store, mock_episodic_store):
    """
    tests that the agent reports failure when it reaches
    its maximum reasoning iterations without a final response
    """

    tool_call = {
        "id": "call_low_credibility_1",
        "name": "get_low_credibility_sponsors",
        "args": {
            "threshold": 0.6,
            "min_studies": 3
        },
        "type": "tool_call"
    }

    # the LLM keeps requesting more tools
    mock_llm.ainvoke.return_value = MagicMock(
        content="Still investigating...",
        tool_calls=[tool_call]
    )

    with patch("agents.track_record_agent._execute_tool", new_callable=AsyncMock) as mock_execute:

        mock_execute.return_value = json.dumps({
            "success": True,
            "sponsors": []
        })

        result = await track_record_node(base_state)

    # 10 iterations should execute
    assert mock_llm.ainvoke.await_count == 10
    assert mock_execute.await_count == 10

    # iteration exhaustion must be recorded as failure
    assert result["agent_failures"] == ["track_record_agent"]
    assert "maximum" in result["error_log"][0].lower()

    mock_episodic_store.save_episode.assert_not_awaited()