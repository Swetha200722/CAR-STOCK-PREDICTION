import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score

# Load datasets
brand_files = {
    'Audi': r"C:\Users\student\OneDrive\Project\main\CarStockPrediction\data\audi.csv",
    'Ford': r"C:\Users\student\OneDrive\Project\main\CarStockPrediction\data\ford.csv",
    'Mercedes': r"C:\Users\student\OneDrive\Project\main\CarStockPrediction\data\mercedes.csv",
    'Toyota': r"C:\Users\student\OneDrive\Project\main\CarStockPrediction\data\toyota.csv",
    'Volkswagen': r"C:\Users\student\OneDrive\Project\main\CarStockPrediction\data\volkswagen.csv"
}

models = {
    'Linear Regression': LinearRegression(),
    'Decision Tree Regressor': DecisionTreeRegressor(random_state=0),
    'Random Forest Regressor': RandomForestRegressor(random_state=0),
    'KNN Regressor': KNeighborsRegressor()
}

while True:
    print("\nAvailable Brands:")
    for i, brand in enumerate(brand_files.keys(), 1):
        print(f"{i}. {brand}")
    print("Type 'exit' to quit.")

    brand_input = input("\nEnter brand number: ").strip().lower()
    if brand_input == 'exit':
        print("Goodbye!")
        break

    try:
        brand_index = int(brand_input) - 1
        brand_name = list(brand_files.keys())[brand_index]
    except (ValueError, IndexError):
        print("❌ Invalid input. Please try again.")
        continue

    print(f"\n=== {brand_name} ===")
    file_path = brand_files[brand_name]
    df = pd.read_csv(file_path)
    price_column = 'Stock_High_Price_USD' if brand_name == 'Toyota' else 'Stock_Price'

    df[price_column] = df[price_column].shift(-1)
    df.dropna(inplace=True)

    X = df[[price_column]]
    y = df[price_column]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    brand_results = {}
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        r2 = r2_score(y_test, y_pred)

        brand_results[name] = {
            'Model': model,
            'R2 Score': r2,
            'y_test': y_test.values,
            'predictions': y_pred,
            'latest_input': X.tail(1),
            'scaler': scaler
        }

    print("\nAvailable models:")
    for i, name in enumerate(brand_results.keys(), 1):
        print(f"{i}. {name}")

    selected = input("\nEnter model numbers (comma separated) to view R² and predict (e.g., 1,2): ").strip().lower()

    try:
        indices = [int(x.strip()) - 1 for x in selected.split(',')]
        model_names = list(brand_results.keys())
        selected_models = {}

        for idx in indices:
            if idx < 0 or idx >= len(model_names):
                print(f"Invalid selection: {idx + 1}")
                continue

            model_name = model_names[idx]
            result = brand_results[model_name]
            r2 = result['R2 Score']

            selected_models[model_name] = result

            print(f"\nModel: {model_name}")
            print(f" Accuracy: {r2:.2f}")

        # Prepare to collect predictions for profit calculation
        import_predictions = {}
        export_predictions = {}

        # Import prediction
        predict_import = input("\nDo you want to see the Import Stock for this brand? (yes/no): ").strip().lower()
        if predict_import == 'yes':
            for name, metrics in selected_models.items():
                model = metrics['Model']
                scaler = metrics['scaler']
                latest_input = metrics['latest_input']
                latest_scaled = scaler.transform(latest_input)
                prediction = model.predict(latest_scaled)[0]
                import_predictions[name] = prediction
                print(f"Import price predicted by {name}: {prediction:.2f} USD (1 USD = 87.58 INR)")
        else:
            print("Import prediction skipped.")

        # Export prediction
        predict_export = input("\nDo you want to predict the Export Stock for this brand? (yes/no): ").strip().lower()
        if predict_export == 'yes':
            for name, metrics in selected_models.items():
                model = metrics['Model']
                scaler = metrics['scaler']
                latest_input = metrics['latest_input']
                latest_scaled = scaler.transform(latest_input)
                prediction = model.predict(latest_scaled)[0] + 1.25  # example adjustment
                export_predictions[name] = prediction
                print(f"Export price predicted by {name}: {prediction:.2f} USD (1 USD = 87.58 INR)")
        else:
            print("Export prediction skipped.")

        # Calculate and print profit if possible
        usd_to_inr_rate = 87.58
        for model_name in selected_models.keys():
            if model_name in import_predictions and model_name in export_predictions:
                profit_usd = export_predictions[model_name] - import_predictions[model_name]
                profit_inr = profit_usd * usd_to_inr_rate
                print(f"💰 Profit predicted by {model_name}: {profit_usd:.2f} USD ≈ {profit_inr:.2f} INR")
            else:
                print(f"Profit cannot be calculated for {model_name} (missing import or export prediction)")

        # Graph display
        show_graph = input("\nDo you want to see the actual vs predicted graph? (yes/no): ").strip().lower()
        if show_graph == "yes":
            for model_name, result in selected_models.items():
                y_true = result['y_test']
                y_pred = result['predictions']
                plt.figure(figsize=(10, 5))
                plt.plot(y_true[:50], label='Actual')
                plt.plot(y_pred[:50], label='Predicted')
                plt.title(f"{brand_name} - {model_name} Prediction")
                plt.xlabel("Sample")
                plt.ylabel("Stock Price")
                plt.legend()
                plt.grid(True)
                plt.tight_layout()
                plt.show()

    except ValueError:
        print("❌ Please enter valid model numbers (e.g., 1,2)")
