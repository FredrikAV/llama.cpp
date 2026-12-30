import base64
import pytest
from utils import *

server: ServerProcess

REPLY = "once upon a time there was a small robot that wanted to see the ocean before the end of the summer"


# hybrid model with an mmproj: its state cannot be rolled back, and there are no checkpoints inside of a reply
@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinylfm3omni()
    server.cache_match_text = True
    server.cache_ram = 0
    server.temperature = 0.0
    server.jinja = True
    server.chat_template = "chatml"


def tokenize(content):
    res = server.make_request("POST", "/tokenize", data={"content": content, "parse_special": True})
    assert res.status_code == 200
    return res.body["tokens"]


def chat(messages, **kwargs):
    res = server.make_request("POST", "/v1/chat/completions", data={
        "messages": messages,
        "max_tokens": 1,
        **kwargs,
    })
    assert res.status_code == 200
    return res.body


# sample a fixed text without the tokens that the tokenizer gives for it
def reply_params():
    return {
        "max_tokens": 200,
        "grammar": f'root ::= "{REPLY}"',
        "logit_bias": [[token, False] for token in tokenize(REPLY)],
    }


def chat_reply(messages):
    res = chat(messages, **reply_params())
    text = res["choices"][0]["message"]["content"]
    assert text == REPLY
    assert res["usage"]["completion_tokens"] > len(tokenize(REPLY)) + 10
    return res, text


def next_turn(messages, text):
    return messages + [{"role": "assistant", "content": text}, {"role": "user", "content": "And then?"}]


MESSAGES = [{"role": "user", "content": "Tell me a story"}]


@pytest.mark.parametrize("enabled", [True, False])
def test_reply_is_reused(enabled):
    server.cache_match_text = enabled
    server.start()

    messages = MESSAGES
    for _ in range(3):
        res, text = chat_reply(messages)
        messages = next_turn(messages, text)
        n_reply_end = res["usage"]["total_tokens"]

        # generating again must not change the cached tokens either
        for _ in range(2):
            timings = chat(messages)["timings"]
            if enabled:
                # the last sampled token is not in the cache
                assert timings["cache_n"] >= n_reply_end - 1
            else:
                assert timings["cache_n"] < res["usage"]["prompt_tokens"]
                break


# the cache ends inside of a token of the new prompt: both ways leave the same number of tokens, but only the text match keeps the state
@pytest.mark.parametrize("cache_ram", [0, 100])
def test_token_split_at_cache_end(cache_ram):
    server.cache_ram = cache_ram
    server.start()

    head = "<|im_start|>user\nTell me a story<|im_end|>\n<|im_start|>assistant\nThe robot wanted to see the"
    word = " ocean"
    ids = tokenize(head) + tokenize(word[:2])
    assert len(tokenize(word)) == 1
    assert tokenize(head + word) == tokenize(head) + tokenize(word)

    def completion(prompt):
        res = server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": 1})
        assert res.status_code == 200
        return res.body["timings"]

    completion(ids)
    if cache_ram:
        completion("An unrelated question about something else entirely, to take over the slot " * 4)
    assert completion(head + word + "<|im_end|>\n<|im_start|>user\nAnd then?<|im_end|>\n")["cache_n"] == len(ids)


def test_edited_reply_is_not_reused():
    server.start()
    res, text = chat_reply(MESSAGES)
    timings = chat(next_turn(MESSAGES, "x" + text))["timings"]
    assert timings["cache_n"] < res["usage"]["prompt_tokens"]


@pytest.mark.parametrize("mixed", [False, True])
def test_token_ids_are_not_changed(mixed):
    server.start()
    res, text = chat_reply(MESSAGES)

    messages = next_turn(MESSAGES, text)
    prompt = server.make_request("POST", "/apply-template", data={"messages": messages}).body["prompt"]
    ids = tokenize(prompt)
    res_ids = server.make_request("POST", "/completion", data={"prompt": [*ids, "x"] if mixed else ids, "n_predict": 1})
    assert res_ids.status_code == 200
    assert res_ids.body["timings"]["cache_n"] < res["usage"]["prompt_tokens"]


def test_cache_prompt_disabled():
    server.start()
    _, text = chat_reply(MESSAGES)
    assert chat(next_turn(MESSAGES, text), cache_prompt=False)["timings"]["cache_n"] == 0


# the logits must be the same as when all the used tokens are processed from the start
def test_same_logits_as_full_processing():
    server.start()
    first = server.make_request("POST", "/completion", data={
        "prompt": "Tell me a story",
        "return_tokens": True,
        **reply_params(),
    }).body

    text = "Tell me a story" + first["content"] + "\n\nAnd then?"
    actual = server.make_request("POST", "/completion", data={"prompt": text, "n_predict": 1, "n_probs": 5}).body
    n_cached = len(tokenize("Tell me a story")) + len(first["tokens"]) - 1
    assert actual["timings"]["cache_n"] >= n_cached

    # the same ids, the tail after the cached tokens is tokenized from the text
    head = tokenize("Tell me a story") + first["tokens"][:-1]
    head_text = "Tell me a story" + server.make_request("POST", "/detokenize", data={"tokens": first["tokens"][:-1]}).body["content"]
    expected = server.make_request("POST", "/completion", data={
        "prompt": [*head, text[len(head_text):]],
        "n_predict": 1,
        "n_probs": 5,
        "cache_prompt": False,
    }).body
    assert expected["timings"]["cache_n"] == 0
    assert expected["tokens_evaluated"] == actual["tokens_evaluated"]

    def top(body):
        return {p["id"]: p["logprob"] for p in body["completion_probabilities"][0]["top_logprobs"]}
    assert top(actual).keys() == top(expected).keys()
    for token, logprob in top(expected).items():
        assert top(actual)[token] == pytest.approx(logprob, abs=0.05)


# the state of the conversation was moved to the RAM cache by another one
def test_reply_is_reused_from_ram_cache():
    server.cache_ram = 100
    server.start()
    res, text = chat_reply(MESSAGES)
    chat([{"role": "user", "content": "An unrelated question about something else entirely, to take over the slot " * 4}])
    timings = chat(next_turn(MESSAGES, text))["timings"]
    assert timings["cache_n"] >= res["usage"]["total_tokens"] - 1


# media chunks before and after the reply
def test_reply_is_reused_with_images():
    def image(color):
        # 8x8 BMP
        header = b"BM" + (54 + 192).to_bytes(4, "little") + bytes(4) + (54).to_bytes(4, "little")
        header += (40).to_bytes(4, "little") + (8).to_bytes(4, "little") * 2 + (1).to_bytes(2, "little") + (24).to_bytes(2, "little") + bytes(24)
        data = base64.b64encode(header + bytes(color) * 64).decode()
        return {"type": "image_url", "image_url": {"url": f"data:image/bmp;base64,{data}"}}

    def question(color):
        return {"role": "user", "content": [{"type": "text", "text": "What is it?"}, image(color)]}

    server.start()
    messages = [question([255, 0, 0])]
    res, text = chat_reply(messages)
    n_cached = res["usage"]["total_tokens"] - 1

    messages += [{"role": "assistant", "content": text}, question([0, 255, 0])]
    res = chat(messages)
    assert res["timings"]["cache_n"] >= n_cached
    n_prompt = res["usage"]["prompt_tokens"]

    # the same history with another first image
    res = chat([question([0, 0, 255]), *messages[1:]])
    assert res["timings"]["cache_n"] < 20
    assert res["usage"]["prompt_tokens"] <= n_prompt
