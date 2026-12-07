
from streamlit.testing.v1 import AppTest
from pathlib import Path


def test_app_starts():

    # Locate the main application file
    app_path = Path(__file__).resolve().parents[1] / "app.py"

    # Run the Streamlit application with more time
    at = AppTest.from_file(str(app_path)).run(timeout=15)

    # Check that the application has no errors
    assert not at.exception

def test_prediction_page():

    app_path = Path(__file__).resolve().parents[1] / "app.py"

    at = AppTest.from_file(str(app_path)).run(timeout=15)

    # Navigate to the Prediction page
    at.sidebar.radio[0].set_value("Prediction").run(timeout=15)

    # Check that the page has no errors
    assert not at.exception


def test_prediction_button():

    app_path = Path(__file__).resolve().parents[1] / "app.py"

    at = AppTest.from_file(str(app_path)).run(timeout=15)

    # Navigate to Prediction page
    at.sidebar.radio[0].set_value("Prediction").run(timeout=15)

    # Click the prediction button
    at.button[0].click().run(timeout=15)

    # Check that no application error occurred
    assert not at.exception

def test_all_pages_navigation():

    app_path = Path(__file__).resolve().parents[1] / "app.py"

    at = AppTest.from_file(str(app_path)).run(timeout=15)

    pages = ["Prediction", "Data Analysis", "About", "Dashboard"]

    for page in pages:

        at.sidebar.radio[0].set_value(page).run(timeout=15)

        assert not at.exception

def test_prediction_inputs():

    app_path = Path(__file__).resolve().parents[1] / "app.py"

    at = AppTest.from_file(str(app_path)).run(timeout=15)

    # Open Prediction page
    at.sidebar.radio[0].set_value("Prediction").run(timeout=15)

    # Check that input fields are displayed
    assert len(at.number_input) > 0
    assert len(at.selectbox) > 0
    assert len(at.button) > 0

    # Check that there are no application errors
    assert not at.exception

def test_prediction_result_display():

    app_path = Path(__file__).resolve().parents[1] / "app.py"

    at = AppTest.from_file(str(app_path)).run(timeout=15)

    # Open Prediction page
    at.sidebar.radio[0].set_value("Prediction").run(timeout=15)

    # Click Predict button
    at.button[0].click().run(timeout=15)

    # Check that a result message is displayed
    assert len(at.success) + len(at.error) > 0

    # Check that there are no application errors
    assert not at.exception

def test_data_analysis_charts():

    app_path = Path(__file__).resolve().parents[1] / "app.py"

    at = AppTest.from_file(str(app_path)).run(timeout=15)

    # Open Data Analysis page
    at.sidebar.radio[0].set_value("Data Analysis").run(timeout=15)

    # Check that charts are displayed
    assert len(at.get("plotly_chart")) > 0

    # Check that there are no application errors
    assert not at.exception
