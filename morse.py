"""Morse code encoding / decoding utilities."""

MORSE_CODE_DICT = {
    'A': '.-', 'B': '-...', 'C': '-.-.', 'D': '-..', 'E': '.',
    'F': '..-.', 'G': '--.', 'H': '....', 'I': '..', 'J': '.---',
    'K': '-.-', 'L': '.-..', 'M': '--', 'N': '-.', 'O': '---',
    'P': '.--.', 'Q': '--.-', 'R': '.-.', 'S': '...', 'T': '-',
    'U': '..-', 'V': '...-', 'W': '.--', 'X': '-..-', 'Y': '-.--',
    'Z': '--..',
    '0': '-----', '1': '.----', '2': '..---', '3': '...--', '4': '....-',
    '5': '.....', '6': '-....', '7': '--...', '8': '---..', '9': '----.',
    '.': '.-.-.-', ',': '--..--', '?': '..--..', "'": '.----.',
    '!': '-.-.--', '/': '-..-.', '(': '-.--.', ')': '-.--.-',
    '&': '.-...', ':': '---...', ';': '-.-.-.', '=': '-...-',
    '+': '.-.-.', '-': '-....-', '_': '..--.-', '"': '.-..-.',
    '$': '...-..-', '@': '.--.-.', ' ': '/',
}

REVERSE_MORSE_DICT = {v: k for k, v in MORSE_CODE_DICT.items() if k != ' '}


class MorseError(Exception):
    pass


def encode(text: str) -> str:
    """Convert plain English text into Morse code (words separated by ' / ')."""
    if text is None:
        return ""
    text = text.upper()
    encoded_chars = []
    for ch in text:
        if ch == ' ':
            encoded_chars.append('/')
        elif ch in MORSE_CODE_DICT:
            encoded_chars.append(MORSE_CODE_DICT[ch])
        else:
            # Unsupported character - keep placeholder so user can see what failed
            encoded_chars.append('?')
    return ' '.join(encoded_chars)


def decode(morse: str) -> str:
    """Convert Morse code into English text.

    Accepts dot/dash tokens separated by spaces, words separated by '/'.
    Raises MorseError on malformed tokens (with the offending token noted).
    """
    if morse is None:
        return ""
    morse = morse.strip()
    if not morse:
        return ""

    words = morse.split('/')
    decoded_words = []
    errors = []

    for word in words:
        tokens = word.strip().split()
        letters = []
        for token in tokens:
            token = token.strip()
            if not token:
                continue
            if token in REVERSE_MORSE_DICT:
                letters.append(REVERSE_MORSE_DICT[token])
            else:
                letters.append('#')  # unknown token marker
                errors.append(token)
        decoded_words.append(''.join(letters))

    result = ' '.join(decoded_words)
    if errors:
        raise MorseError(f"Unrecognized Morse token(s): {', '.join(errors)} | Partial result: {result}")
    return result


def is_valid_morse(morse: str) -> bool:
    allowed = set('.- /\n\t')
    return all(c in allowed for c in morse)
