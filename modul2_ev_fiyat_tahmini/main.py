from ev_fiyat_tahmin import CaliforniaHousingData
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor

if __name__ == "__main__":
    housing = CaliforniaHousingData()
    housing.load()
    x,y = housing.verı_yukle()
    x_train, x_test, y_train, y_test = housing.veriyi_hazirla(x, y)

    modeller = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42),
    }

    for isim, model in modeller.items():
        train_score, test_score, mae = housing.model_egit_ve_degerlendir(model, x_train, x_test, y_train, y_test)
        print(f"{isim}: Train Score: {train_score:.4f}, Test Score: {test_score:.4f}, MAE: {mae:.4f}")