import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
#te dhenat
df = pd.read_csv("C:/Users/LENOVO/Desktop/SEMESTRI 6 DETYRA DHE NOTES/analiza e te dhenave/Projekti 1/stroke-data.csv")
# Zevendeso vlerat qe mungojne (NA) me medianen e seciles kolone numerike
df.fillna(df.median(numeric_only=True), inplace=True)

# Konverto vlerat negative ne vlera pozitive
numerical_columns = df.select_dtypes(include=['number']).columns
df[numerical_columns] = df[numerical_columns].abs()

# Largo numrat decimal duke lene vetem 1 shifer pas presjes dhjetore
df[numerical_columns] = df[numerical_columns].round(1)

# Normalizimi i te dhenave numerike ne intervalin [0,1]
scaler = MinMaxScaler()
df[numerical_columns] = scaler.fit_transform(df[numerical_columns])

glucose_column = 'avg_glucose_level'
if glucose_column in df.columns:
    scale_glucose = df[glucose_column]
    intervals = [0, 0.33,0.66, 1.0]
    labels = [1, 2, 3]  # 1: ulet, 2: normal, 3: e lart
    df[glucose_column] = pd.cut(scale_glucose, bins=intervals, labels=labels, include_lowest=True).astype(int)
    
categorical_columns = df.select_dtypes(include=['object']).columns
encoder = LabelEncoder()
for col in categorical_columns:
    try:
        df[col] = encoder.fit_transform(df[col].astype(str))
    except:
        print(f"Probleme me kolonen: {col}")

df.to_csv('prove.csv', index=False)

# Shfaq 5 rreshtat e pare
print(df.head())

