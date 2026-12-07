import json
from unittest.mock import patch

import pytest
import requests

from embedding_client import get_embedding


URL = "http://127.0.0.1:8001/embed"


def make_response(status_code, json_body=None):
    response = requests.Response()
    response.status_code = status_code
    response.url = URL
    response.headers["Content-Type"] = "application/json"
    response._content = (
        json.dumps(json_body).encode("utf-8")
        if json_body is not None
        else b""
    )
    return response


def ok_response(embedding=None):
    if embedding is None:
        embedding = [0.1, -0.2, 0.3]
    return make_response(200, {"embedding": embedding})


def http_error_response(status_code):
    return make_response(status_code, {"detail": "error"})


def test_success_returns_embedding():
    with patch(
        "requests.post",
        return_value=ok_response([1.0, 2.0, 3.0])
    ) as mock_post:
        result = get_embedding(
            "hello",
            {"max_retries": 2, "initial_delay": 0}
        )

    assert result == [1.0, 2.0, 3.0]
    assert mock_post.call_count == 1


def test_retry_on_temporary_error_then_success():
    responses = [
        http_error_response(500),
        ok_response([0.5, 0.6]),
    ]

    with patch("requests.post", side_effect=responses) as mock_post, \
            patch("time.sleep") as mock_sleep:
        result = get_embedding(
            "hello",
            {
                "max_retries": 2,
                "initial_delay": 1,
                "multiplier": 2,
                "timeout": 2,
            },
        )

    assert result == [0.5, 0.6]
    assert mock_post.call_count == 2
    mock_sleep.assert_called_once_with(1)


def test_permanent_error_raises_immediately():
    with patch(
        "requests.post",
        return_value=http_error_response(404)
    ) as mock_post:
        with pytest.raises(requests.exceptions.HTTPError):
            get_embedding("hello", {"max_retries": 3})

    assert mock_post.call_count == 1


def test_timeout_is_retried():
    responses = [
        requests.exceptions.Timeout("simulated timeout"),
        ok_response([7.0, 8.0]),
    ]

    with patch("requests.post", side_effect=responses) as mock_post, \
            patch("time.sleep"):
        result = get_embedding(
            "hello",
            {"max_retries": 2, "initial_delay": 0}
        )

    assert result == [7.0, 8.0]
    assert mock_post.call_count == 2


def test_timeout_exhausts_attempts():
    with patch(
        "requests.post",
        side_effect=requests.exceptions.Timeout("always")
    ) as mock_post, patch("time.sleep"):
        with pytest.raises(RuntimeError):
            get_embedding(
                "hello",
                {"max_retries": 2, "initial_delay": 0}
            )

    assert mock_post.call_count == 3


def test_no_retries_means_one_attempt():
    with patch(
        "requests.post",
        side_effect=requests.exceptions.Timeout("boom")
    ) as mock_post, patch("time.sleep") as mock_sleep:
        with pytest.raises(RuntimeError):
            get_embedding(
                "hello",
                {"max_retries": 0, "initial_delay": 1}
            )

    assert mock_post.call_count == 1
    assert mock_sleep.call_count == 0


def test_exponential_backoff_delays():
    with patch(
        "requests.post",
        side_effect=requests.exceptions.Timeout("boom")
    ), patch("time.sleep") as mock_sleep:
        with pytest.raises(RuntimeError):
            get_embedding(
                "hello",
                {
                    "max_retries": 2,
                    "initial_delay": 1,
                    "multiplier": 2,
                },
            )

    delays = [call.args[0] for call in mock_sleep.call_args_list]
    assert delays == [1, 2]


def test_request_payload_and_timeout():
    with patch("requests.post", return_value=ok_response()) as mock_post:
        get_embedding("hello", {"timeout": 5})

    args, kwargs = mock_post.call_args
    assert args[0] == URL
    assert kwargs["json"] == {"text": "hello"}
    assert kwargs["timeout"] == 5
