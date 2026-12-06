from pakko.telegram.formatting import markdown_to_telegram_html, split_markdown_as_telegram_html


def test_markdown_to_telegram_html_formats_headings_and_bold() -> None:
    assert markdown_to_telegram_html("### Что важно\n**Факт**") == "<b>Что важно</b>\n<b>Факт</b>"


def test_markdown_to_telegram_html_escapes_plain_html() -> None:
    assert markdown_to_telegram_html("<script>**x**</script>") == (
        "&lt;script&gt;<b>x</b>&lt;/script&gt;"
    )


def test_split_markdown_as_telegram_html_returns_html_chunks() -> None:
    chunks = list(split_markdown_as_telegram_html("### Заголовок"))
    assert chunks == ["<b>Заголовок</b>"]


def test_markdown_to_telegram_html_strips_nested_bold_in_heading() -> None:
    assert markdown_to_telegram_html("### **Что важно**") == "<b>Что важно</b>"


def test_markdown_to_telegram_html_formats_markdown_links() -> None:
    assert (
        markdown_to_telegram_html("Источник: [OpenAI](https://platform.openai.com/docs)")
        == 'Источник: <a href="https://platform.openai.com/docs">OpenAI</a>'
    )


def test_markdown_to_telegram_html_formats_real_answer_shape() -> None:
    text = (
        "Если ты имеешь в виду **сентябрь 2026 в Steam**\n\n"
        "### Что я могу сказать точно\n"
        "- **SteamDB** — календарь"
    )
    assert markdown_to_telegram_html(text) == (
        "Если ты имеешь в виду <b>сентябрь 2026 в Steam</b>\n\n"
        "<b>Что я могу сказать точно</b>\n"
        "- <b>SteamDB</b> — календарь"
    )


def test_markdown_to_telegram_html_keeps_parentheses_inside_link_url() -> None:
    assert (
        markdown_to_telegram_html("Источник: [страница](https://example.com/wiki/Test_(demo))")
        == 'Источник: <a href="https://example.com/wiki/Test_(demo)">страница</a>'
    )


def test_markdown_to_telegram_html_leaves_broken_link_as_plain_text() -> None:
    assert (
        markdown_to_telegram_html("Источник: [страница](https://example.com/broken link)")
        == "Источник: [страница](https://example.com/broken link)"
    )


def test_long_markdown_url_near_boundary_keeps_the_complete_anchor() -> None:
    url = "https://example.test/" + "q" * 4000
    result = list(split_markdown_as_telegram_html("a" * 3890 + f"\n[Источник]({url})"))
    assert sum(chunk.count(f'<a href="{url}">Источник</a>') for chunk in result) == 1


def test_long_code_block_reopens_pre_and_keeps_unicode_and_entities() -> None:
    code = "🔍 <x> & value\n" * 500
    result = list(split_markdown_as_telegram_html(f"```text\n{code}```"))
    assert len(result) > 1
    assert all(
        chunk.startswith("<pre><code>") and chunk.endswith("</code></pre>") for chunk in result
    )
    assert "".join(result).count("🔍") == 500
    assert "".join(result).count("&lt;x&gt;") == 500


def test_html_fallback_keeps_nested_and_indented_code_as_literal_text() -> None:
    literal = "[sample](https://example.test/)"
    text = f"    {literal}\n\n> ```markdown\n> {literal}\n> ```"
    html = markdown_to_telegram_html(text)
    assert html.count(f"<pre><code>{literal}</code></pre>") == 2
