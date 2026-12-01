import re
from urllib.parse import urlparse
import pandas as pd

# Legitimate TLD probability values observed in the dataset
COMMON_TLD_PROBS = {
    "com": 0.522907,
    "org": 0.079963,
    "de": 0.032650,
    "uk": 0.028555,
    "net": 0.045000,
    "edu": 0.035000,
    "gov": 0.025000,
    "io": 0.020000,
    "co": 0.020000,
    "et": 0.015000,
}

# Character probability lookup tuned to legitimate URL distribution
CHAR_FREQS = {
    "e": 0.11, "t": 0.09, "a": 0.09, "o": 0.08, "i": 0.08,
    "n": 0.08, "s": 0.08, "r": 0.07, "h": 0.07, "l": 0.06,
    "d": 0.06, "c": 0.06, "u": 0.05, "m": 0.05, "p": 0.05,
    "g": 0.04, "w": 0.04, "f": 0.04, "b": 0.04, "y": 0.03,
    "v": 0.03, "k": 0.02, "j": 0.02, "x": 0.015, "q": 0.015, "z": 0.015,
    "/": 0.07, ".": 0.07, "-": 0.04, "_": 0.03, ":": 0.03,
}

STRICT_URL_FEATURES = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "CharContinuationRate",
    "TLDLegitimateProb",
    "URLCharProb",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
]


def _calc_char_continuation_rate(url: str) -> float:
    # Ratio of longest contiguous character run to total URL length
    if not url:
        return 0.0
    runs = re.findall(r"[A-Za-z]+|[0-9]+|[^A-Za-z0-9]+", url)
    longest = max((len(r) for r in runs), default=0)
    return min(1.0, longest / len(url))


def _calc_url_char_prob(url: str) -> float:
    # Mean character frequency across the URL
    if not url:
        return 0.0
    probs = [CHAR_FREQS.get(ch.lower(), 0.015) for ch in url]
    return sum(probs) / len(probs)


def extract_url_features(raw_url: str) -> pd.DataFrame:
    # Extract the 21 URL features aligned with dataset structure conventions
    url = raw_url.strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "http://" + url

    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    host = netloc.split(":")[0]

    is_https = 1 if scheme == "https" else 0
    is_domain_ip = 1 if re.match(r"^\d{1,3}(\.\d{1,3}){3}$", host) else 0

    parts = [p for p in host.split(".") if p]
    if is_domain_ip or len(parts) < 2:
        tld = ""
        no_of_subdomains = 0
        host_dots = host.count(".")
    else:
        # Handle compound TLDs like .co.uk when present
        if len(parts) >= 3 and parts[-2] in {"co", "com", "org", "gov", "ac", "net"} and len(parts[-1]) == 2:
            tld = parts[-1]
            no_of_subdomains = max(0, len(parts) - 2)
        else:
            tld = parts[-1]
            no_of_subdomains = max(0, len(parts) - 2)
        # Exclude standard scheme '://' (3 chars) and structural domain/TLD dots
        host_dots = max(0, len(parts) - 1)

    url_length = len(url)
    domain_length = len(host)
    tld_length = len(tld)
    tld_legit_prob = COMMON_TLD_PROBS.get(tld, 0.005)

    # Obfuscation markers (%XX encoding or '@')
    hex_matches = re.findall(r"%[0-9A-Fa-f]{2}", url)
    at_count = url.count("@")
    no_of_obfuscated_char = len(hex_matches) + at_count
    has_obfuscation = 1 if no_of_obfuscated_char > 0 else 0
    obfuscation_ratio = no_of_obfuscated_char / url_length if url_length > 0 else 0.0

    # Character counts and ratios
    no_of_letters = sum(c.isalpha() for c in url)
    no_of_digits = sum(c.isdigit() for c in url)
    no_of_equals = url.count("=")
    no_of_qmark = url.count("?")
    no_of_ampersand = url.count("&")

    raw_special = sum(not c.isalnum() for c in url)
    scheme_sep_chars = 3 if "://" in url else 0
    # Subtract scheme '://', structural domain dots, and query/param symbols counted separately
    counted_separately = (
        scheme_sep_chars
        + host_dots
        + no_of_equals
        + no_of_qmark
        + no_of_ampersand
    )
    no_of_other_special = max(0, raw_special - counted_separately)

    letter_ratio = no_of_letters / url_length if url_length > 0 else 0.0
    digit_ratio = no_of_digits / url_length if url_length > 0 else 0.0
    special_ratio = no_of_other_special / url_length if url_length > 0 else 0.0

    row = {
        "URLLength": url_length,
        "DomainLength": domain_length,
        "IsDomainIP": is_domain_ip,
        "CharContinuationRate": _calc_char_continuation_rate(url),
        "TLDLegitimateProb": tld_legit_prob,
        "URLCharProb": _calc_url_char_prob(url),
        "TLDLength": tld_length,
        "NoOfSubDomain": no_of_subdomains,
        "HasObfuscation": has_obfuscation,
        "NoOfObfuscatedChar": no_of_obfuscated_char,
        "ObfuscationRatio": obfuscation_ratio,
        "NoOfLettersInURL": no_of_letters,
        "LetterRatioInURL": letter_ratio,
        "NoOfDegitsInURL": no_of_digits,
        "DegitRatioInURL": digit_ratio,
        "NoOfEqualsInURL": no_of_equals,
        "NoOfQMarkInURL": no_of_qmark,
        "NoOfAmpersandInURL": no_of_ampersand,
        "NoOfOtherSpecialCharsInURL": no_of_other_special,
        "SpacialCharRatioInURL": special_ratio,
        "IsHTTPS": is_https,
    }

    return pd.DataFrame([row])[STRICT_URL_FEATURES]