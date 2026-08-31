import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns
from matplotlib.pyplot import figure
from sklearn.compose import ColumnTransformer, make_column_transformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

#  캘리포니아 집값 예측
'''
X : 특성 8개 있음
y : 주택가격
'''

    # DataFrame 으로 만들어서 현재 경로에 california_housing.csv 이름의 파일로 저장
from sklearn.datasets import fetch_california_housing
X, y = fetch_california_housing(as_frame=True, return_X_y=True)
# X = data.data
# y = data.target
data = pd.merge(X, y, how='inner', left_index=True, right_index=True)
data.to_csv("california_housing.csv")
'''
    # 데이터 정보 확인 : 다음 2개 반드시 포함 (shape / describe)
# print(df.head(2))
print(df.shape)       # (20640, 9)
# print(df.info())    # 모든 컬럼 float
print(df.describe())

    # 칼럼별 결측치 갯수 파악
print(df.isna().sum())  # 결측치 포함된 컬럼 0 개
# print(df.duplicated().sum())
'''
    # 가격의 분포를 히스토그램으로 확인
# plt.figure(figsize=(5,5))
# sns.histplot(data=df, x="MedHouseVal", bins=103)
# plt.show()

    # 이상치 확인 (평균 방 및 침실 개수 / 평균 인구수 및 가구 인원수 )
df = pd.read_csv("california_housing.csv")
print(df[['AveRooms', 'AveBedrms', 'Population', 'AveOccup']].describe(
    percentiles=[.01, .25, .5, .75, .95, .99]
))              # 오름차순 정렬 후 분위(하위 ~ 상위) 평균값을 표시해 줄 때 구간 설정하는 옵션
                # 이상치 발견을 위해 .01 = 즉 1퍼센트와 .99 = 즉 99퍼센트를 넣었음
                # 이상치는 1퍼, 99퍼의 값과 min-max 값을 비교해보면 알 수 있음

    # 데이터 학습 준비
outlier_cols = ['AveRooms', 'AveBedrms', 'Population', 'AveOccup']

for c in outlier_cols:
    lower = df[c].quantile(0.01)        # 'df[c]' Series에서 1퍼 지점에 해당하는 값을 계산 (하한선)
    upper = df[c].quantile(0.99)        # 'df[c]' Series에서 99퍼 지점에 해당하는 값을 계산 (상한선)
    df[c] = df[c].clip(lower,upper)     # .clip(a,b) : 하한보다 낮은 값은 a로 대체, 상한보다 높은 값은 b로 대체
                                        # clip 함수 = 경계에 해당하는 값으로 이상치들을 잡아서 바꾸고 그 영향을 줄임

features = ['AveRooms', 'AveBedrms', 'Population', 'AveOccup',"MedInc", "HouseAge", "Latitude", "Longitude"]
X = df[features]   # 전처리 이후에 뽑아야 함
y = df["MedHouseVal"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

sc = StandardScaler()
X_train = sc.fit_transform(X_train) # pipeline 을 쓰면 작성하지 않아도 됨
X_test = sc.transform(X_test)   # 마찬가지

    # 모델 학습 예측
m = LinearRegression()

m.fit(X_train, y_train)
y_pred = m.predict(X_test)

    # 평 가
mae = mean_absolute_error(y_test, y_pred)
r2s = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print("mae : " , mae)
print("rmse : " , rmse)
print("r2 : " , r2s)




# # 파 이 프 라 인 (사이킷을 통해 가능한 전처리; 결/인/스 + 모델) - 전처리 누수를 방지하기 위한 함수
# pipe = make_pipeline(
#     sc,m)             # make_pipeline(전처리, 전처리, 전처리, ..., 모델)
# 파이프라인을 만든 후엔 모델 객체 'm' 을 파이프라인 객체 'pipe' 로 대체해줘야 함. 아직 잘 모르겠음.
