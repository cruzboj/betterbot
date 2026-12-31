"""Download a text from the web and cut an excerpt of about 700 words from it.

    text = fetch(how, where)          the whole text, on one line
    between(text, start, stop)        the text from the phrase `start` up to the phrase `stop` (drops title pages, menus)
    excerpt(text, part, n_words)      ~n_words from the first sentence after `part` of the text (0 = the opening,
                                      0.5 = the middle), ending on a full sentence

how / where:
    web         page address                  the paragraphs of a web page (site banners left out)
    wiki        "host|article title"          a wiki article, without headings and the end sections
    wikisource  "host|page title"             a book page of Wikisource, without its header and notes
    book        address of a .txt or .htm     a whole book
    xkcd        "first-last"                  the written transcripts of these comics
    pepper      "episode folder;..."          the English speech of Pepper&Carrot episodes

Only the Python standard library is used. Certificates are always checked.
"""
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser

USER_AGENT = {"User-Agent": "Mozilla/5.0 (compatible; text-fetcher/1.0)"}
VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
SKIPPED_TAGS = {"script", "style", "nav", "header", "footer", "noscript", "svg", "form", "table", "sup", "title"}
SKIPPED_CLASSES = re.compile(r"noexport|header|footer|pagenum|reference|mw-editsection|toc|licen[sc]e|navbox|noprint|"
                             r"wst-gloss|sidenote|catlinks")
BLOCK_TAGS = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "tr", "dd", "dt"}
BANNER = re.compile(r"official website|\.gov website|\.gov means|\.mil|https:// |sensitive information|"
                    r"^Editor.s note|^Credit:|padlock|^Share |cookies|to ensure it is accurate|lesson plan|What's New|subject matter experts|subscriptions to|"
                    r"^(Learn|Read) more|^Last (updated|reviewed)|^Sources? ", re.IGNORECASE)
CREDITS = re.compile(r"licen[sc]e|patreon|creative commons|attribution", re.IGNORECASE)
PEPPER = "https://www.peppercarrot.com/0_sources/"


def get(address, tries=4):
    """The page as text. Waits and tries again when the site says there were too many requests (429)."""
    request = urllib.request.Request(urllib.parse.quote(address, safe=":/?&=%#,+"), headers=USER_AGENT)
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                raw = response.read()
            break
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == tries - 1:
                raise
            time.sleep(20 * (attempt + 1))
    return decode(raw)


def decode(raw):
    """Bytes to text: UTF-8 (a few broken bytes are dropped), or Windows-1252 when most special characters fail."""
    text = raw.decode("utf-8-sig", "replace")
    broken = text.count("\ufffd")
    special = sum(ord(character) > 127 for character in text)
    if broken > special / 2:
        return raw.decode("cp1252", "replace")
    return text.replace("\ufffd", "")


class _Blocks(HTMLParser):
    """Collects the visible text of a page, one string per block (paragraph, line, ...)."""

    def __init__(self, only_paragraphs):
        super().__init__(convert_charrefs=True)
        self.only_paragraphs = only_paragraphs
        self.blocks, self.current = [], []
        self.skipping = []           # open tags since (and including) the one whose content is skipped
        self.in_paragraph = False

    def _close_block(self):
        block = " ".join("".join(self.current).split())
        if block:
            self.blocks.append(block)
        self.current = []

    def handle_starttag(self, tag, attrs):
        if self.skipping:
            if tag not in VOID_TAGS:
                self.skipping.append(tag)
            return
        attrs = dict(attrs)
        marks = f"{attrs.get('class') or ''} {attrs.get('id') or ''}"
        skipped = tag in SKIPPED_TAGS or (tag not in ("html", "body") and SKIPPED_CLASSES.search(marks))
        if skipped and tag not in VOID_TAGS:
            self.skipping.append(tag)
            return
        if tag in BLOCK_TAGS:
            self._close_block()
        if tag == "p":
            self.in_paragraph = True

    def handle_endtag(self, tag):
        if self.skipping:
            if tag in self.skipping:
                while self.skipping.pop() != tag:
                    pass
            return
        if tag in BLOCK_TAGS:
            self._close_block()
        if tag == "p":
            self.in_paragraph = False

    def handle_data(self, data):
        if not self.skipping and (self.in_paragraph or not self.only_paragraphs):
            self.current.append(data)


def html_blocks(page, only_paragraphs=False):
    """The visible text of an html page as a list of blocks."""
    parser = _Blocks(only_paragraphs)
    parser.feed(page)
    parser._close_block()
    return parser.blocks


def wiki_body(extract):
    """A wiki article's plain text without its end sections and headings, on one line."""
    body = re.split(r"\n==\s*(See also|References|Notes|Further reading|External links)\s*==", extract)[0]
    return " ".join(re.sub(r"(?m)^=+[^=\n]+=+\s*$", "", body).split())


def without_line_numbers(poem):
    """A poem without the printed line numbers stuck to the end of its lines ("soul.90 XI." -> "soul. XI.")."""
    return re.sub(r"(?<=[^\W\d])\d{1,3}(?=\s|$)|(?<=[.,;:!?\u2014\u201d\"'\u2019])\d{1,3}(?=\s|$)", "", poem)


def svg_lines(svg):
    """The speech in a comic page: one string per text element, top to bottom as stored in the file."""
    lines = []
    for block in re.findall(r"(?is)<(?:text|flowRoot)\b.*?</(?:text|flowRoot)>", svg):
        words = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", block)).split())
        words = re.sub(r"Edit this one, all others? (one )?are linked", "", words).strip()     # note to translators
        if words:
            lines.append(words)
    return lines


def xkcd_lines(transcript):
    """A comic's transcript without the title text (the hover joke) and without the brackets of descriptions."""
    transcript = re.sub(r"(?s)\{\{.*?\}\}", " ", transcript)
    return " ".join(re.sub(r"\[\[|\]\]|<<|>>", " ", transcript).split())


def fetch(how, where):
    """The whole text of one source (see the top of the file for `how` and `where`)."""
    if how == "web":
        blocks = html_blocks(get(where), only_paragraphs=True)
        return " ".join(b for b in blocks if len(b.split()) > 7 and not BANNER.search(b))
    if how == "wiki":
        host, title = where.split("|")
        query = urllib.parse.urlencode({"action": "query", "prop": "extracts", "explaintext": 1, "format": "json",
                                        "titles": title, "redirects": 1})
        pages = json.loads(get(f"https://{host}/w/api.php?{query}"))["query"]["pages"]
        return wiki_body(list(pages.values())[0].get("extract", ""))
    if how == "wikisource":
        host, title = where.split("|")
        query = urllib.parse.urlencode({"action": "parse", "page": title, "prop": "text", "format": "json",
                                        "redirects": 1})
        answer = json.loads(get(f"https://{host}/w/api.php?{query}"))
        if "parse" not in answer:
            raise ValueError(f"no page {title!r} on {host}")
        return without_line_numbers(" ".join(html_blocks(answer["parse"]["text"]["*"])))
    if how == "book":
        page = get(where)
        if re.search(r"(?i)<html|<body|<p[ >]", page[:20000]):
            return " ".join(html_blocks(page))
        return " ".join(page.split())
    if how == "xkcd":
        first, last = (int(number) for number in where.split("-"))
        comics = []
        for number in range(first, last + 1):
            comics.append(xkcd_lines(json.loads(get(f"https://xkcd.com/{number}/info.0.json"))["transcript"]))
            time.sleep(0.3)
        return " ".join(comic for comic in comics if comic)
    if how == "pepper":
        lines = []
        for episode in where.split(";"):
            folder = f"{PEPPER}{episode}/lang/en/"
            pages = sorted(set(re.findall(r'href="([^"?/]+P\d+\.svg)"', get(folder))))
            for page in pages[1:]:                    # the first page is the title
                page_lines = svg_lines(get(folder + page))
                if not CREDITS.search(" ".join(page_lines)):
                    lines += page_lines
                time.sleep(0.3)
        return " ".join(lines)
    raise ValueError(f"unknown how: {how!r}")


def between(text, start="", stop=""):
    """`text` from the first `start` up to the next `stop` (not included). An empty phrase cuts nothing."""
    if start:
        if start not in text:
            raise ValueError(f"start phrase not found: {start!r}")
        text = text[text.index(start):]
    if stop:
        if stop not in text:
            raise ValueError(f"stop phrase not found: {stop!r}")
        text = text[:text.index(stop)]
    return text.strip()


def excerpt(text, part=0.0, n_words=700):
    """About n_words of `text` from the first sentence after `part` of it, ending on a full sentence."""
    text = " ".join(text.split())
    if part > 0:
        position = int(len(text) * part)
        sentence_start = re.compile("(?<=[.!?\u201d\"]) (?=[A-Z\u201c\"])").search(text, position)
        text = text[sentence_start.end() if sentence_start else position:]
    words = text.split()
    if len(words) <= n_words:
        return text
    cut = " ".join(words[:n_words])
    ends = [match.end() for match in re.finditer("[.!?][\u201d\u2019\"')]*(?= |$)", cut)]
    return cut[:ends[-1]] if ends else cut
