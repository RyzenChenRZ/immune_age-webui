from __future__ import annotations

import re


def test_home_page_contains_form_and_result(client, bundle):
    response = client.get("/")
    assert response.status_code == 200
    html = response.text
    assert 'id="predictionForm"' in html
    assert 'id="resultCard"' in html
    first = bundle.features[0]
    assert first["label_zh"] in html
    assert first["label_en"] in html
    assert "Shapley" in html
    # The calculator page stays focused: long explanations live on /model-card.
    assert 'id="method"' not in html
    assert 'id="faq"' not in html
    assert 'id="model"' not in html


def test_home_page_renders_current_panel_inputs(client, bundle):
    html = client.get("/").text
    assert html.count("data-key=") == len(bundle.features)
    for feature in bundle.features:
        assert f'data-key="{feature["key"]}"' in html


def test_pages_do_not_use_inline_style_or_script(client):
    for path in ("/", "/model-card"):
        html = client.get(path).text
        assert "<style" not in html.lower()
        assert not re.search(r"\sstyle=", html, re.I), path
        assert not re.search(r"<script(?![^>]*src=)", html, re.I), path


def test_model_card_has_metrics_and_figures(client, bundle):
    response = client.get("/model-card")
    assert response.status_code == 200
    html = response.text
    assert "importance-bar" in html
    assert "/model-assets/shap_importance.png" in html
    assert "MAE" in html and "R²" in html
    assert 'id="method"' in html
    assert 'id="faq"' in html
    for feature in bundle.features:
        assert feature["label_zh"] in html
        assert feature["label_en"] in html
    assert "否则保留原面板" not in html


def test_bilingual_markup(client):
    html = client.get("/").text
    assert "lang-zh" in html
    assert "lang-en" in html
    assert "免疫年龄" in html
    assert "Immune Age" in html


def test_error_page(client):
    response = client.get("/missing-page")
    assert response.status_code == 404
    assert "页面暂时不可用" in response.text
    assert "This page is temporarily unavailable" in response.text
