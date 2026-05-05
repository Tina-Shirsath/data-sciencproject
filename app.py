import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, accuracy_score, confusion_matrix, classification_report
from sklearn.datasets import fetch_california_housing, make_classification
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import norm
import random
import io
import base64

# Set page config
st.set_page_config(
    page_title="Smart Data Science Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark mode
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
        color: #fafafa;
    }
    .sidebar .sidebar-content {
        background-color: #262730;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
    }
    .stTextInput>div>div>input {
        background-color: #262730;
        color: #fafafa;
    }
    .stSelectbox>div>div>select {
        background-color: #262730;
        color: #fafafa;
    }
    .stSlider>div>div>div {
        background-color: #4CAF50;
    }
</style>
""", unsafe_allow_html=True)

# Cache data loading
@st.cache_data
def load_titanic_data():
    titanic = sns.load_dataset('titanic')
    return titanic

@st.cache_data
def load_housing_data():
    housing = fetch_california_housing()
    df = pd.DataFrame(housing.data, columns=housing.feature_names)
    df['PRICE'] = housing.target
    return df

@st.cache_data
def generate_spam_data():
    X, y = make_classification(n_samples=1000, n_features=20, n_classes=2, random_state=42)
    df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(20)])
    df['is_spam'] = y
    return df

@st.cache_data
def load_movielens_sample():
    # Create a small sample MovieLens-like dataset
    users = ['User1', 'User2', 'User3', 'User4', 'User5']
    movies = ['Movie1', 'Movie2', 'Movie3', 'Movie4', 'Movie5', 'Movie6', 'Movie7', 'Movie8']
    ratings = np.random.randint(1, 6, size=(len(users), len(movies)))
    df = pd.DataFrame(ratings, index=users, columns=movies)
    return df

# Cache ML models
@st.cache_data
def train_linear_regression():
    housing = load_housing_data()
    X = housing.drop('PRICE', axis=1)
    y = housing['PRICE']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    return model, rmse, X_test.columns.tolist()

@st.cache_data
def train_logistic_regression():
    titanic = load_titanic_data()
    titanic_clean = titanic[['survived', 'pclass', 'sex', 'age', 'fare']].dropna()
    titanic_clean['sex'] = titanic_clean['sex'].map({'male': 0, 'female': 1})
    X = titanic_clean.drop('survived', axis=1)
    y = titanic_clean['survived']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LogisticRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    return model, accuracy, X_test.columns.tolist()

# Functions for each page

def home_dashboard():
    st.title("🏠 Home Dashboard")
    st.markdown("Welcome to the Smart Data Science Dashboard!")

    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Datasets", "4")
    with col2:
        st.metric("ML Models", "2")
    with col3:
        st.metric("Visualizations", "10+")
    with col4:
        st.metric("Features", "20+")

    st.markdown("---")
    st.subheader("Quick Overview")
    st.write("This dashboard integrates data analysis, statistics, machine learning, and recommendations.")
    st.write("Navigate using the sidebar to explore different sections.")

def data_explorer():
    st.title("🔍 Data Explorer")

    # File uploader
    uploaded_file = st.file_uploader("Upload a CSV file", type="csv")

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        st.info("Upload a CSV file or use sample data below.")
        sample_data = st.selectbox("Choose sample dataset", ["Titanic", "Housing", "Spam"])
        if sample_data == "Titanic":
            df = load_titanic_data()
        elif sample_data == "Housing":
            df = load_housing_data()
        else:
            df = generate_spam_data()

    st.subheader("Data Preview")
    st.dataframe(df.head())

    # Data Summary
    st.subheader("Data Summary")
    col1, col2 = st.columns(2)
    with col1:
        st.write("Shape:", df.shape)
        st.write("Columns:", list(df.columns))
    with col2:
        st.write("Missing Values:")
        st.write(df.isnull().sum())

    # Interactive Filters
    st.subheader("Interactive Filters")
    if df.select_dtypes(include=[np.number]).shape[1] > 0:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        filter_col = st.selectbox("Filter by column", numeric_cols)
        min_val, max_val = st.slider(f"Range for {filter_col}", float(df[filter_col].min()), float(df[filter_col].max()), (float(df[filter_col].min()), float(df[filter_col].max())))
        df_filtered = df[(df[filter_col] >= min_val) & (df[filter_col] <= max_val)]
    else:
        df_filtered = df

    # Charts
    st.subheader("Visualizations")
    chart_type = st.selectbox("Chart Type", ["Bar Chart", "Histogram", "Scatter Plot", "Heatmap"])
    if chart_type == "Bar Chart":
        if df_filtered.select_dtypes(include=[object]).shape[1] > 0:
            cat_col = st.selectbox("Categorical Column", df_filtered.select_dtypes(include=[object]).columns.tolist())
            fig = px.bar(df_filtered[cat_col].value_counts())
            st.plotly_chart(fig)
    elif chart_type == "Histogram":
        if df_filtered.select_dtypes(include=[np.number]).shape[1] > 0:
            num_col = st.selectbox("Numeric Column", df_filtered.select_dtypes(include=[np.number]).columns.tolist())
            fig = px.histogram(df_filtered, x=num_col)
            st.plotly_chart(fig)
    elif chart_type == "Scatter Plot":
        if df_filtered.select_dtypes(include=[np.number]).shape[1] > 1:
            num_cols = df_filtered.select_dtypes(include=[np.number]).columns.tolist()
            x_col = st.selectbox("X-axis", num_cols)
            y_col = st.selectbox("Y-axis", num_cols)
            fig = px.scatter(df_filtered, x=x_col, y=y_col)
            st.plotly_chart(fig)
    elif chart_type == "Heatmap":
        if df_filtered.select_dtypes(include=[np.number]).shape[1] > 1:
            corr = df_filtered.select_dtypes(include=[np.number]).corr()
            fig = px.imshow(corr, text_auto=True)
            st.plotly_chart(fig)

    # Download processed data
    st.subheader("Download Processed Data")
    csv = df_filtered.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="processed_data.csv">Download CSV</a>'
    st.markdown(href, unsafe_allow_html=True)

def statistics_lab():
    st.title("📊 Statistics Lab")

    tab1, tab2 = st.tabs(["Linear Algebra", "Probability & Statistics"])

    with tab1:
        st.subheader("Matrix Calculator")
        st.write("Enter a square matrix (comma-separated values, rows separated by new lines):")
        matrix_input = st.text_area("Matrix", "1,2,3\n4,5,6\n7,8,9")
        try:
            matrix = np.array([[float(x) for x in row.split(',')] for row in matrix_input.split('\n') if row.strip()])
            if matrix.shape[0] == matrix.shape[1]:
                st.write("Matrix:")
                st.write(matrix)
                st.write("Determinant:", np.linalg.det(matrix))
                if np.linalg.det(matrix) != 0:
                    st.write("Inverse:")
                    st.write(np.linalg.inv(matrix))
                else:
                    st.write("Matrix is singular, no inverse exists.")
            else:
                st.error("Matrix must be square.")
        except:
            st.error("Invalid matrix input.")

    with tab2:
        st.subheader("Probability Simulator")
        sim_type = st.selectbox("Simulation Type", ["Coin Toss", "Normal Distribution"])
        if sim_type == "Coin Toss":
            n_tosses = st.slider("Number of tosses", 10, 1000, 100)
            if st.button("Simulate"):
                with st.spinner("Simulating..."):
                    results = [random.choice(['Heads', 'Tails']) for _ in range(n_tosses)]
                    heads = results.count('Heads')
                    tails = results.count('Tails')
                    st.write(f"Heads: {heads}, Tails: {tails}")
                    fig = px.bar(x=['Heads', 'Tails'], y=[heads, tails])
                    st.plotly_chart(fig)
        elif sim_type == "Normal Distribution":
            mean = st.slider("Mean", -10.0, 10.0, 0.0)
            std = st.slider("Standard Deviation", 0.1, 5.0, 1.0)
            n_samples = st.slider("Number of samples", 100, 10000, 1000)
            if st.button("Generate"):
                with st.spinner("Generating..."):
                    samples = np.random.normal(mean, std, n_samples)
                    st.write(f"Sample Mean: {np.mean(samples):.2f}")
                    st.write(f"Sample Std: {np.std(samples):.2f}")
                    fig = px.histogram(samples, nbins=50)
                    st.plotly_chart(fig)

def titanic_analysis():
    st.title("🚢 Titanic Analysis")

    titanic = load_titanic_data()

    st.subheader("Data Overview")
    st.dataframe(titanic.head())

    # Data Cleaning
    st.subheader("Data Cleaning")
    st.write("Missing values before cleaning:")
    st.write(titanic.isnull().sum())
    titanic_clean = titanic.copy()
    titanic_clean['age'].fillna(titanic_clean['age'].median(), inplace=True)
    titanic_clean['embarked'].fillna(titanic_clean['embarked'].mode()[0], inplace=True)
    titanic_clean.drop('deck', axis=1, inplace=True)
    st.write("Missing values after cleaning:")
    st.write(titanic_clean.isnull().sum())

    # EDA
    st.subheader("Exploratory Data Analysis")
    col1, col2 = st.columns(2)
    with col1:
        fig = px.histogram(titanic_clean, x='age', color='survived', barmode='overlay')
        st.plotly_chart(fig)
    with col2:
        fig = px.bar(titanic_clean['pclass'].value_counts(), title="Passenger Class Distribution")
        st.plotly_chart(fig)

    # Survival Insights
    st.subheader("Survival Insights")
    survival_by_class = titanic_clean.groupby('pclass')['survived'].mean()
    fig = px.bar(survival_by_class, title="Survival Rate by Class")
    st.plotly_chart(fig)

    survival_by_sex = titanic_clean.groupby('sex')['survived'].mean()
    fig = px.bar(survival_by_sex, title="Survival Rate by Sex")
    st.plotly_chart(fig)

    # Correlation Heatmap
    st.subheader("Correlation Heatmap")
    numeric_cols = titanic_clean.select_dtypes(include=[np.number]).columns
    corr = titanic_clean[numeric_cols].corr()
    fig = px.imshow(corr, text_auto=True)
    st.plotly_chart(fig)

def ml_models():
    st.title("🤖 ML Models")

    tab1, tab2 = st.tabs(["Regression (House Price)", "Classification (Titanic Survival)"])

    with tab1:
        st.subheader("Linear Regression - House Price Prediction")
        if st.button("Train Model"):
            with st.spinner("Training model..."):
                model, rmse, features = train_linear_regression()
                st.success("Model trained!")
                st.write(f"RMSE: {rmse:.2f}")

                # Feature importance (coefficients)
                fig = px.bar(x=features, y=model.coef_)
                st.plotly_chart(fig)

        st.subheader("Make Prediction")
        housing = load_housing_data()
        features = housing.drop('PRICE', axis=1).columns.tolist()
        inputs = {}
        for feature in features:
            inputs[feature] = st.number_input(f"{feature}", value=float(housing[feature].mean()))
        if st.button("Predict Price"):
            model, _, _ = train_linear_regression()
            prediction = model.predict([list(inputs.values())])
            st.write(f"Predicted Price: ${prediction[0]:.2f}")

    with tab2:
        st.subheader("Logistic Regression - Titanic Survival Prediction")
        if st.button("Train Model"):
            with st.spinner("Training model..."):
                model, accuracy, features = train_logistic_regression()
                st.success("Model trained!")
                st.write(f"Accuracy: {accuracy:.2f}")

                # Confusion Matrix
                titanic = load_titanic_data()
                titanic_clean = titanic[['survived', 'pclass', 'sex', 'age', 'fare']].dropna()
                titanic_clean['sex'] = titanic_clean['sex'].map({'male': 0, 'female': 1})
                X = titanic_clean.drop('survived', axis=1)
                y = titanic_clean['survived']
                _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                y_pred = model.predict(X_test)
                cm = confusion_matrix(y_test, y_pred)
                fig = px.imshow(cm, text_auto=True, x=['Predicted Died', 'Predicted Survived'], y=['Actual Died', 'Actual Survived'])
                st.plotly_chart(fig)

        st.subheader("Make Prediction")
        pclass = st.selectbox("Passenger Class", [1, 2, 3])
        sex = st.selectbox("Sex", ["Male", "Female"])
        age = st.number_input("Age", min_value=0.0, max_value=100.0, value=30.0)
        fare = st.number_input("Fare", min_value=0.0, value=50.0)
        sex_encoded = 1 if sex == "Female" else 0
        if st.button("Predict Survival"):
            model, _, _ = train_logistic_regression()
            prediction = model.predict([[pclass, sex_encoded, age, fare]])
            prob = model.predict_proba([[pclass, sex_encoded, age, fare]])[0]
            st.write(f"Prediction: {'Survived' if prediction[0] == 1 else 'Died'}")
            st.write(f"Probability of Survival: {prob[1]:.2f}")

def recommendation_system():
    st.title("🎬 Recommendation System")

    movielens = load_movielens_sample()

    st.subheader("Movie Ratings Matrix")
    st.dataframe(movielens)

    # Cosine Similarity
    similarity = cosine_similarity(movielens.T)  # Movies as rows
    similarity_df = pd.DataFrame(similarity, index=movielens.columns, columns=movielens.columns)

    st.subheader("Movie Similarity Matrix")
    fig = px.imshow(similarity_df, text_auto=True)
    st.plotly_chart(fig)

    # Recommendations
    st.subheader("Get Recommendations")
    user = st.selectbox("Select User", movielens.index.tolist())
    movie = st.selectbox("Select Movie", movielens.columns.tolist())

    if st.button("Get Recommendations"):
        user_ratings = movielens.loc[user]
        movie_similarities = similarity_df[movie]
        
        # Simple collaborative filtering: recommend movies similar to the selected one that user hasn't rated highly
        recommendations = []
        for m in movielens.columns:
            if m != movie and user_ratings[m] < 3:  # User hasn't rated it highly
                score = movie_similarities[m]
                recommendations.append((m, score))
        
        recommendations.sort(key=lambda x: x[1], reverse=True)
        st.write("Recommended movies:")
        for rec_movie, score in recommendations[:3]:
            st.write(f"{rec_movie}: Similarity score {score:.2f}")

# Main app
def main():
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Home Dashboard", "Data Explorer", "Statistics Lab", "Titanic Analysis", "ML Models", "Recommendation System"])

    if page == "Home Dashboard":
        home_dashboard()
    elif page == "Data Explorer":
        data_explorer()
    elif page == "Statistics Lab":
        statistics_lab()
    elif page == "Titanic Analysis":
        titanic_analysis()
    elif page == "ML Models":
        ml_models()
    elif page == "Recommendation System":
        recommendation_system()

    # Footer
    st.sidebar.markdown("---")
    st.sidebar.write("Built with ❤️ using Streamlit")

if __name__ == "__main__":
    main()