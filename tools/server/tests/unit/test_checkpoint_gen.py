import pytest
from utils import *

server: ServerProcess

STEP = 16
N_REPLY = 100


# hybrid model: its state cannot be rolled back
@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinylfm3omni()
    server.checkpoint_gen_step = STEP
    server.cache_ram = 0
    server.temperature = 0.0


def completion(prompt, **kwargs):
    res = server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": 1, "return_tokens": True, **kwargs})
    assert res.status_code == 200
    return res.body


def generate():
    prompt = server.make_request("POST", "/tokenize", data={"content": "Tell me a story about a small robot"}).body["tokens"]
    res = completion(prompt, n_predict=N_REPLY, ignore_eos=True)
    assert len(res["tokens"]) == N_REPLY
    return prompt, res["tokens"]


def top(body):
    return {p["id"]: p["logprob"] for p in body["completion_probabilities"][0]["top_logprobs"]}


# another token than the one at the cut
def change(tokens, n_cut):
    return tokens[:n_cut] + [tokens[n_cut] + 1, *tokens[:8]]


@pytest.mark.parametrize("n_removed", [2, STEP // 2, STEP])
def test_cut_reply(n_removed):
    server.start()
    prompt, reply = generate()
    tokens = prompt + reply
    n_cut = len(tokens) - n_removed
    actual = completion(change(tokens, n_cut), n_probs=5)
    assert n_cut - STEP <= actual["timings"]["cache_n"] <= n_cut

    # the restored state must give the same logits as full processing
    expected = completion(change(tokens, n_cut), n_probs=5, cache_prompt=False)
    assert expected["timings"]["cache_n"] == 0
    assert top(actual).keys() == top(expected).keys()
    for token, logprob in top(expected).items():
        assert top(actual)[token] == pytest.approx(logprob, abs=0.05)


def test_disabled():
    server.checkpoint_gen_step = 0
    server.start()
    prompt, reply = generate()
    tokens = prompt + reply
    assert completion(change(tokens, len(tokens) - 2))["timings"]["cache_n"] < len(prompt)


# only the last two are kept, a change before them goes back to the prompt
def test_change_at_reply_start():
    server.start()
    prompt, reply = generate()
    tokens = prompt + reply
    assert completion(change(tokens, len(prompt) + STEP * 2))["timings"]["cache_n"] < len(prompt)


# with more than two, a change far before the end keeps a part of the reply
@pytest.mark.parametrize("n_removed", [2, 20, 35, 50, 65, 80])
def test_change_in_middle(n_removed):
    server.checkpoint_gen_max = 5
    server.start()
    prompt, reply = generate()
    tokens = prompt + reply
    n_cut = len(tokens) - n_removed
    actual = completion(change(tokens, n_cut), n_probs=5)
    assert n_cut - STEP * 2 <= actual["timings"]["cache_n"] <= n_cut

    expected = completion(change(tokens, n_cut), n_probs=5, cache_prompt=False)
    assert top(actual).keys() == top(expected).keys()
    for token, logprob in top(expected).items():
        assert top(actual)[token] == pytest.approx(logprob, abs=0.05)


# the checkpoints of the reply must not push out the one of the prompt
def test_max_keeps_prompt_checkpoint():
    server.checkpoint_gen_max = 100
    server.n_ctx_checkpoints = 5
    server.start()
    prompt, _ = generate()
    assert completion(prompt)["timings"]["cache_n"] >= len(prompt) - 5


# a long reply after a prompt that grew in small steps must not remove the older checkpoints of the prompt
def test_reply_keeps_older_prompt_checkpoints():
    server.checkpoint_gen_max = 5
    server.checkpoint_min_step = 100
    server.start()
    tokens = [1000 + i for i in range(400)]
    for n in range(40, len(tokens) + 1, 40):
        completion(tokens[:n])
    reply = completion(tokens, n_predict=250, ignore_eos=True)["tokens"]
    assert len(reply) == 250

    # at most min-step plus one request before the cut, the last tokens of a prompt are not in its checkpoint
    n_cut = 260
    res = completion(change(tokens + reply, n_cut))
    assert n_cut - 100 - 40 - 4 <= res["timings"]["cache_n"] <= n_cut


# the checkpoints follow the state to the RAM cache
def test_cut_reply_from_ram_cache():
    server.cache_ram = 100
    server.start()
    prompt, reply = generate()
    completion("An unrelated question about something else entirely, to take over the slot " * 4)
    tokens = prompt + reply
    n_cut = len(tokens) - 2
    assert completion(change(tokens, n_cut))["timings"]["cache_n"] >= n_cut - STEP


# the chat template removes the whitespace at the end of a reply, a part of it is already in the cache
def test_trimmed_reply():
    server.jinja = True
    server.chat_template_file = "../../../models/templates/Qwen4-35B-A3B.jinja"
    server.cache_match_text = True
    server.start()

    def chat(messages, **kwargs):
        res = server.make_request("POST", "/v1/chat/completions", data={
            "messages": messages,
            "max_tokens": 1,
            "chat_template_kwargs": {"enable_thinking": False},
            **kwargs,
        })
        assert res.status_code == 200
        return res.body

    text = "once upon a time there was a small robot that wanted to see the ocean\\n\\n  \\n"
    messages = [{"role": "user", "content": "Tell me a story"}]
    res = chat(messages, max_tokens=200, grammar=f'root ::= "{text}"')
    reply = res["choices"][0]["message"]["content"]
    assert reply == text.replace("\\n", "\n")

    messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": "And then?"}]
    n_white = 5 # at most one token for each character
    assert chat(messages)["timings"]["cache_n"] >= res["usage"]["total_tokens"] - 1 - n_white - STEP
