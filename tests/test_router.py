import sys
import os

# Prepend the repo python/ dir to sys.path at the top
python_dir = os.path.join(os.path.dirname(__file__), '..', 'python')
sys.path.insert(0, python_dir)

from tnd.router import RouterPolicy, prefix_signature  # noqa: E402


# ---------------------------------------------------------------------------
# prefix_signature tests
# ---------------------------------------------------------------------------

def test_prefix_signature_chat_cohort():
    """1. Two chat requests with the SAME system+leading context but DIFFERENT final user turn

    produce the SAME key (that's the cascade cohort). Different context -> different key.
    """
    req_a = {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Compare Python and JS."},
            {"role": "user", "content": "Which is faster?"}
        ]
    }
    req_b = {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Compare Python and JS."},
            {"role": "user", "content": "Give me a code snippet."}
        ]
    }
    req_c = {
        "messages": [
            {"role": "system", "content": "You are a specialized assistant."},
            {"role": "user", "content": "Compare Python and JS."},
            {"role": "user", "content": "Which is faster?"}
        ]
    }

    key_a, tokens_a = prefix_signature(req_a)
    key_b, tokens_b = prefix_signature(req_b)
    key_c, tokens_c = prefix_signature(req_c)

    assert key_a != ""
    assert key_a == key_b
    assert tokens_a == tokens_b
    assert key_a != key_c


def test_prefix_signature_single_message():
    """2. Single-message chat hashes the whole message (no [:-1] drop).

    est_tokens ~= len(text)//4 (assert within +/-1 of the formula on a known string).
    """
    req = {
        "messages": [
            {"role": "user", "content": "Hello, world!"}
        ]
    }
    key, tokens = prefix_signature(req)
    # The whole message is hashed, including role and separator format: "user:Hello, world!"
    expected_text = "user:Hello, world!"
    expected_tokens = len(expected_text) // 4

    assert key != ""
    assert abs(tokens - expected_tokens) <= 1
    assert tokens == expected_tokens


def test_prefix_signature_completions():
    """3. Completion request ({'prompt': '...'}) yields a nonempty key sized from the prompt;

    list-prompt is joined. Empty body ({}) and empty prompt -> ('', 0).
    """
    # 3.1 String prompt yields a nonempty key sized from the prompt
    req_str = {"prompt": "This is a prompt."}
    key_str, tokens_str = prefix_signature(req_str)
    assert key_str != ""
    assert tokens_str == len("This is a prompt.") // 4

    # 3.2 List prompt is joined with a newline
    req_list = {"prompt": ["Hello", "World"]}
    key_list, tokens_list = prefix_signature(req_list)
    assert key_list != ""
    assert tokens_list == len("Hello\nWorld") // 4

    # 3.3 Empty body and empty prompt -> ('', 0)
    key_empty_body, tokens_empty_body = prefix_signature({})
    assert key_empty_body == ""
    assert tokens_empty_body == 0

    key_empty_prompt, tokens_empty_prompt = prefix_signature({"prompt": ""})
    assert key_empty_prompt == ""
    assert tokens_empty_prompt == 0


# ---------------------------------------------------------------------------
# RouterPolicy tests
# ---------------------------------------------------------------------------

def test_router_policy_short_prefix():
    """4. Short prefix: est_tokens < min_prefix_tokens -> ALWAYS 'trtllm',

    even if called many times (cohort never matters below the length floor).
    """
    policy = RouterPolicy(min_prefix_tokens=768)
    key = "some_valid_key"
    for i in range(10):
        decision = policy.decide(key, est_tokens=100, now=1.0)
        assert decision == "trtllm"


def test_router_policy_empty_key():
    """5. Empty key -> 'trtllm'."""
    policy = RouterPolicy()
    decision = policy.decide("", est_tokens=1000, now=1.0)
    assert decision == "trtllm"


def test_router_policy_cohort_ramp():
    """6. Cohort ramp: long-prefix key, min_shared_seqs=4:

    the first 3 concurrent decide() calls (same now, no release) return 'trtllm',
    the 4th and beyond return 'tnd' (live inflight reaches 4). Use a prefix
    with est_tokens >= min_prefix_tokens.
    """
    policy = RouterPolicy(min_prefix_tokens=768, min_shared_seqs=4)
    key = "long_prefix_key"

    # First 3 concurrent decide() calls return 'trtllm'
    assert policy.decide(key, 1000, now=1.0) == "trtllm"
    assert policy.decide(key, 1000, now=1.0) == "trtllm"
    assert policy.decide(key, 1000, now=1.0) == "trtllm"

    # 4th and 5th return 'tnd'
    assert policy.decide(key, 1000, now=1.0) == "tnd"
    assert policy.decide(key, 1000, now=1.0) == "tnd"


def test_router_policy_stickiness():
    """7. Stickiness: after the key goes hot (returns 'tnd'), release all inflight,

    then a SINGLE later decide() at now within sticky_s still returns 'tnd'
    (hot_until window); a decide() at now AFTER hot_until+window (and inflight low)
    returns 'trtllm'.
    """
    policy = RouterPolicy(min_prefix_tokens=768, min_shared_seqs=4, sticky_s=5.0)
    key = "sticky_key"

    # Drive it to hot (4 requests) at now=1.0
    for _ in range(3):
        assert policy.decide(key, 1000, now=1.0) == "trtllm"
    assert policy.decide(key, 1000, now=1.0) == "tnd"

    # Release all 4 inflight
    for _ in range(4):
        policy.release(key)

    # Check that inflight is 0
    assert policy.stats()["inflight"] == 0

    # A single decide() call within sticky_s (now=2.0, which is < 1.0 + 5.0) still returns 'tnd'
    assert policy.decide(key, 1000, now=2.0) == "tnd"

    # Release the single inflight from the previous call
    policy.release(key)

    # A decide() at now after hot_until+window returns 'trtllm'
    # The previous decide was at 2.0, so hot_until was updated to 2.0 + 5.0 = 7.0.
    # At now=12.0, 12.0 > 7.0, and older arrivals at 1.0/2.0 are pruned (since now - t > window_s).
    assert policy.decide(key, 1000, now=12.0) == "trtllm"


def test_router_policy_window_pruning():
    """8. Window pruning: with min_shared_seqs=4 and NO releases is dominated by inflight;

    to test arrival-window pruning, call decide()+release() 3 times at t=0 (inflight returns to 0
    each time, arrivals=3 within window), then a 4th decide at t=0 -> arrivals=4 -> 'tnd';
    but the same 4th call at t=window_s+0.1 -> old arrivals pruned, live=1 -> 'trtllm'
    (given not hot). Use a fresh policy/key per sub-case.
    """
    # Sub-case A: 4th call at t=0 -> 'tnd'
    policy_a = RouterPolicy(min_prefix_tokens=768, min_shared_seqs=4, window_s=2.0)
    key_a = "window_key_a"

    for _ in range(3):
        assert policy_a.decide(key_a, 1000, now=0.0) == "trtllm"
        policy_a.release(key_a)

    assert policy_a.decide(key_a, 1000, now=0.0) == "tnd"

    # Sub-case B: 4th call at t=window_s+0.1 -> 'trtllm'
    policy_b = RouterPolicy(min_prefix_tokens=768, min_shared_seqs=4, window_s=2.0)
    key_b = "window_key_b"

    for _ in range(3):
        assert policy_b.decide(key_b, 1000, now=0.0) == "trtllm"
        policy_b.release(key_b)

    # 4th decide at t = window_s + 0.1 = 2.1
    assert policy_b.decide(key_b, 1000, now=2.1) == "trtllm"


def test_router_policy_max_shared_seqs():
    """9. max_shared_seqs ceiling: min_shared_seqs=2, max_shared_seqs=3;

    drive inflight to 5 (5 decides no release) -> the 4th/5th (live>max) return 'trtllm'
    (above the cascade smem ceiling). Assert a call while live>max_shared_seqs returns 'trtllm'.
    """
    policy = RouterPolicy(min_prefix_tokens=768, min_shared_seqs=2, max_shared_seqs=3)
    key = "max_seqs_key"

    # Call 1: live = 1 -> 'trtllm'
    assert policy.decide(key, 1000, now=0.0) == "trtllm"
    # Call 2: live = 2 -> 'tnd'
    assert policy.decide(key, 1000, now=0.0) == "tnd"
    # Call 3: live = 3 -> 'tnd'
    assert policy.decide(key, 1000, now=0.0) == "tnd"
    # Call 4: live = 4 -> exceeds max_shared_seqs -> 'trtllm'
    assert policy.decide(key, 1000, now=0.0) == "trtllm"
    # Call 5: live = 5 -> exceeds max_shared_seqs -> 'trtllm'
    assert policy.decide(key, 1000, now=0.0) == "trtllm"


def test_router_policy_release_decrements_inflight():
    """10. release() decrements inflight (assert via stats() before/after)."""
    policy = RouterPolicy(min_prefix_tokens=768)
    key = "release_key"

    assert policy.stats()["inflight"] == 0
    policy.decide(key, 1000, now=0.0)
    assert policy.stats()["inflight"] == 1
    policy.release(key)
    assert policy.stats()["inflight"] == 0
