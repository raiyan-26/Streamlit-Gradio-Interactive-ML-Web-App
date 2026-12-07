"""Local Streamlit app for an educational historical classification model."""
from pathlib import Path
import json
import joblib
import streamlit as st
from predictor import FEATURES, MAX_AGE, MAX_FARE, make_feature_row, predict_profile

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / 'model.joblib'

st.set_page_config(page_title='Titanic Survival Classifier', page_icon='🚢', layout='wide')


@st.cache_resource(show_spinner='Loading the saved classifier...')
def load_model():
    """Only load the trusted model bundled with this project; cache the resource."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError('model.joblib')
    model = joblib.load(MODEL_PATH)
    if list(model.feature_names_in_) != FEATURES or list(model.classes_) != [0, 1]:
        raise ValueError('Saved model schema does not match the app.')
    return model


st.caption('INTERNCIRCLE  /  DATA SCIENCE & AI  /  PROJECT 05')
st.title('Titanic Survival Classifier')
st.write('Explore how a saved decision tree classifies a fictional historical passenger profile.')
st.info('Educational example only. Use fictional values; do not enter personal information. The output is not advice or a real-world safety estimate.', icon='ℹ️')

left, right = st.columns([1, 1], gap='large')
with left:
    with st.container(border=True):
        st.subheader('Passenger profile')
        with st.form('profile_form', clear_on_submit=False):
            pclass = st.selectbox('Ticket class', [1, 2, 3], index=1,
                                 format_func=lambda x: {1: '1 — First', 2: '2 — Second', 3: '3 — Third'}[x])
            sex = st.radio('Recorded sex', ['female', 'male'], horizontal=True)
            age = st.slider('Age (years)', 0.0, MAX_AGE, 30.0, 0.5)
            fare = st.slider('Fare paid (dataset units)', 0.0, MAX_FARE, 15.0, 0.5)
            submitted = st.form_submit_button('Predict survival', type='primary', use_container_width=True)

        if submitted:
            try:
                make_feature_row(pclass, sex, age, fare)
                model = load_model()
                probability, prediction = predict_profile(model, pclass, sex, age, fare)
            except FileNotFoundError:
                st.session_state.pop('prediction_result', None)
                st.error('The saved model is missing. Run python train_model.py and try again.')
            except ValueError as exc:
                st.session_state.pop('prediction_result', None)
                st.error(f'Please check the input or saved model. {exc}')
            except Exception:
                st.session_state.pop('prediction_result', None)
                st.error('Could not load or predict with the saved model. Recreate it using train_model.py.')
            else:
                st.session_state.prediction_result = {
                    'probability': probability, 'prediction': prediction,
                    'pclass': pclass, 'sex': sex, 'age': age, 'fare': fare,
                }

with right:
    with st.container(border=True):
        st.subheader('Model result')
        result = st.session_state.get('prediction_result')
        if result is None:
            st.info('Choose your fictional passenger values and select Predict survival.')
            st.caption('The model is loaded from model.joblib when you make the first prediction.')
        else:
            st.metric('Estimated survival probability', f'{result["probability"]:.1%}')
            st.progress(result['probability'])
            outcome = 'Survived' if result['prediction'] == 1 else 'Did not survive'
            st.markdown(f'**Predicted historical class:** {outcome}')
            st.caption(f'Last submitted profile: class {result["pclass"]}, {result["sex"]}, '
                       f'age {result["age"]:g}, fare {result["fare"]:g}.')
            st.caption('This is the fitted tree’s leaf proportion, not a calibrated probability or a guarantee.')
        st.divider()
        try:
            metrics = json.loads((ROOT / 'model_metrics.json').read_text(encoding='utf-8'))
            st.markdown('**About the saved model**')
            st.write(f'Decision tree, depth 4 | Test accuracy: {metrics["test_accuracy"]:.1%}')
            st.caption(f'Trained on {metrics["training_rows"]} historical records; evaluated on {metrics["test_rows"]} held-out records.')
        except (OSError, ValueError, KeyError):
            st.caption('Decision tree classifier trained on the historical Titanic dataset.')

with st.expander('How the prediction works and limitations'):
    st.write('The form builds a one-row DataFrame in the training order: pclass, sex, age, fare. '
             'The bundled pipeline contains the training-only median imputer and the depth-4 tree.')
    st.write('The model is based on a small historical sample, uses only four features and misses some actual survivors in testing. '
             'It does not describe present-day safety or causation. The app does not request or store personal information.')
