"""Optional ChatML scorer using llama-cpp-python. A scorer owns one sequential context."""

from .choices import LETTERS, validate


def messages(question, options, language="en"):
    q, opts = validate(question, options)
    if any("<|" in x or "|>" in x for x in (q, *opts)):
        raise ValueError("Reserved delimiter")
    if language not in ("en", "it"):
        raise ValueError("Unsupported choice prompt language")
    conjunction = " or " if language == "en" else " o "
    labels = ", ".join(LETTERS[: len(opts) - 1]) + conjunction + LETTERS[len(opts) - 1]
    system = (
        f"Reply only with the letter of the correct answer: {labels}."
        if language == "en"
        else f"Rispondi solo con la lettera della risposta corretta: {labels}."
    )
    user = q + "\n" + "\n".join(f"{letter}. {text}" for letter, text in zip(LETTERS, opts))
    return system, user


def chatml(system, user):
    return f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"


class ChatMLScorer:
    """For GGUFs with explicit ChatML markers and single-token answer labels."""

    def __init__(self, path, threads=6, context=1024, language="en"):
        if language not in ("en", "it"):
            raise ValueError("Unsupported choice prompt language")
        self.language = language
        from llama_cpp import Llama

        if threads < 1 or context < 128:
            raise ValueError("Invalid thread or context setting")
        self.model = Llama(
            model_path=str(path),
            n_ctx=context,
            n_batch=min(512, context),
            n_gpu_layers=0,
            n_threads=threads,
            n_threads_batch=threads,
            verbose=False,
        )
        self.last_tokens = 0
        self.last_reused = 0
        template = self.model.metadata.get("tokenizer.chat_template", "")
        if not all(
            s in template and len(self.encode(s)) == 1 for s in ("<|im_start|>", "<|im_end|>")
        ):
            self.close()
            raise ValueError(
                "Expected an explicit ChatML model. Use a chat adapter for other formats."
            )

    def encode(self, text):
        return self.model.tokenize(text.encode("utf8"), add_bos=False, special=True)

    def __call__(self, question, options):
        ids = self.encode(chatml(*messages(question, options, self.language)))
        m = self.model
        if len(ids) >= m.n_ctx():
            raise ValueError("Input exceeds the model context")
        labels = [self.encode(c) for c in LETTERS[: len(options)]]
        if any(len(x) != 1 for x in labels) or len({x[0] for x in labels}) != len(labels):
            raise ValueError("Labels must be distinct single tokens")
        keep = 0
        for a, b in zip(m.input_ids[: m.n_tokens], ids[:-1]):
            if int(a) != b:
                break
            keep += 1
        m.n_tokens = keep
        m.eval(ids[keep:])
        self.last_tokens = len(ids)
        self.last_reused = keep
        return tuple(float(m._ctx.get_logits()[x[0]]) for x in labels)

    def close(self):
        self.model.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
