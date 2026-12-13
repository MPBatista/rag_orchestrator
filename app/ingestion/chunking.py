import re

def _split_oversized(paragraph: str, max_len: int):
    """Divide um parágrafo maior que max_len em pedaços <= max_len.
    Tenta quebrar em fronteiras de frase; recorre a janelas de caracteres
    quando uma frase sozinha excede max_len."""
    parts = re.split(r"(?<=[.!?])\s+", paragraph)
    pieces = []
    buf = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(part) > max_len:
            # frase única maior que max_len: despeja o buffer e corta em janelas
            if buf.strip():
                pieces.append(buf.strip())
                buf = ""
            for i in range(0, len(part), max_len):
                pieces.append(part[i:i + max_len])
            continue
        if len(buf) + len(part) + 1 <= max_len:
            buf = (buf + " " + part).strip()
        else:
            if buf.strip():
                pieces.append(buf.strip())
            buf = part
    if buf.strip():
        pieces.append(buf.strip())
    return pieces


def semantic_chunk(text, max_len=500):
    # quebra por parágrafos (linhas em branco)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text)]
    paragraphs = [p for p in paragraphs if p]

    chunks = []
    buffer = ""

    for p in paragraphs:
        if len(p) > max_len:
            # parágrafo grande demais: despeja o buffer e o divide
            if buffer.strip():
                chunks.append(buffer.strip())
                buffer = ""
            chunks.extend(_split_oversized(p, max_len))
            continue
        if len(buffer) + len(p) + 1 <= max_len:
            buffer = (buffer + " " + p).strip()
        else:
            if buffer.strip():
                chunks.append(buffer.strip())
            buffer = p

    if buffer.strip():
        chunks.append(buffer.strip())

    return [c for c in chunks if c.strip()]
