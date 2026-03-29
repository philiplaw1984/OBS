import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn import svm
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn import tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.naive_bayes import MultinomialNB
from xgboost import XGBClassifier
from xgboost import plot_importance
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from matplotlib import pyplot
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedKFold
import shap
# import lime                # 这里我把lime隐去了，因为lime要在vscode上用矩池云运算
# import lime.lime_tabular



data = pd.read_csv('./***.csv')
# data = pd.read_csv(r'C:\***\example.csv')  # 数据存放的文件路径
np.set_printoptions(suppress=True)
y = data["***"].values                 # y值“case”表示结局事件，要放在最后一列，根据数据实际情况修改
X = data.iloc[:, 0:49].values           # 影响因素：第一列为0，49表示一共有多少影响因素，需要根据实际情况修改。

skf = StratifiedKFold(n_splits=5, random_state=None, shuffle=False)   # 做多少折交叉验证，这里是5折交叉。

# 调用模型，但是并未经过任何调参操作，使用默认值
# lr_model = XGBClassifier()                                 #1
# lr_model = LogisticRegression()                            #2
# lr_model = tree.DecisionTreeClassifier()                   #3
# lr_model = KNeighborsClassifier()                          #4
# lr_model = GaussianNB()                                    #5
# lr_model = MultinomialNB()                                 #6
# lr_model = MLPClassifier()                                 #7
lr_model = RandomForestClassifier()                        #8

# 这里是影响因素的罗列，自己根据需求更改。
col = ["***", "****", "*****"]



# 下面是shap的解释器
importance = np.zeros(shape=(3335, 39))   #一共多少个病例（行），多少列影响因素
for train, test in skf.split(X, y):
    lr_model.fit(X[train], y[train])


    explainer = shap.TreeExplainer(lr_model)

    # Define K (number of summarized background samples)
    # K = 29  # Adjust this value based on your needs
    # Summarize the background data using K-means
    # summarized_data = shap.kmeans(X[train], K)
    # Create the explainer with the summarized data
    # explainer = shap.KernelExplainer(lr_model.predict_proba,summarized_data)

    # explainer = shap.KernelExplainer(lr_model.predict_proba, X[train])
    shap_values = explainer.shap_values(X)
    # shap.summary_plot(shap_values, df, plot_type="bar")

    shapV = shap_values[0]
    shapV = shap_values[1]
    for i in range(0, 3335):     # 病例（行）
        for j in range(0, 39):   # 影响因素（列）
            # importance[i][j] += shap_values[i][j]
            importance[i][j] += shapV[i][j]

    # LIME ed by philip 09/03/23
    # visual_ind = 5  # TP fold1 5 21 22 26 29 32 34 35 39 50 51 64 70 71 72 93 103
    # visual_ind = 0  # TN 我们看第一个病人，可以看任意病人
    #FN fold1 13 20 40 63 112 115 118
    # visual_ind = 40  # FN fold2 35 38 39 69 82 92 95 110 117
    # visual_ind = 2  # FP

    test_pred = lr_model.predict(X[test])
    print(test_pred)
    print(y[test])
    print(test)

    a = y[test]
    for i in range(0, len(test_pred)):
        if(test_pred[i]==1 and a[i]==0):
            print(i)

    errors = test_pred - y[test]
    sorted_errors = np.argsort(abs(errors))

# 解释器2是lime
    train_X = X[train]
    test_X = X[test]
    # explainer2 = lime.lime_tabular.LimeTabularExplainer(train_X, feature_names=col, class_names=['case'],
    #                                                   verbose=True, mode='regression')
    # print('Error =', errors[visual_ind])
    # exp = explainer2.explain_instance(test_X[0], lr_model.predict, num_features=41)               # 影响因素（列）
    # exp.show_in_notebook(show_table=True)
    # exp.as_pyplot_figure()
    a = 1

for i in range(0, 3335):              # 病例（行）
    for j in range(0, 39):            # 影响因素（列）
        importance[i][j] = importance[i][j] / 10

df = pd.DataFrame(X, columns=col)
shap.summary_plot(importance, df)                      #对重要性（影响因素）做点图
shap.summary_plot(importance, df, plot_type="bar")     #对重要性（影响因素）做柱状图

# 对单个影响因素做点状分布图
# shap.dependence_plot("APACHEII", shap_values, df, interaction_index=None)                  #可以看交互作用
# shap.dependence_plot("Scr", shap_values, df, interaction_index=None)
# shap.dependence_plot("LDH", shap_values, df, interaction_index=None)
# shap.dependence_plot("BUN", shap_values, df, interaction_index=None)
# shap.dependence_plot("MB", shap_values, df, interaction_index=None)
# shap.dependence_plot("TG", shap_values, df, interaction_index=None)
# shap.dependence_plot("Na", shap_values, df, interaction_index=None)                  #可以看交互作用
# shap.dependence_plot("DBP", shap_values, df, interaction_index=None)
# shap.dependence_plot("RR", shap_values, df, interaction_index=None)
# shap.dependence_plot("LDL", shap_values, df, interaction_index=None)
# shap.dependence_plot("Age", shap_values, df, interaction_index=None)
# shap.dependence_plot("PT", shap_values, df, interaction_index=None)
# shap.dependence_plot("Total calcium", shap_values, df, interaction_index=None)                  #可以看交互作用
# shap.dependence_plot("HCT", shap_values, df, interaction_index=None)
# shap.dependence_plot("Globulin", shap_values, df, interaction_index=None)
# shap.dependence_plot("Amylase", shap_values, df, interaction_index=None)
# shap.dependence_plot("PDW", shap_values, df, interaction_index=None)
# shap.dependence_plot("HDL", shap_values, df, interaction_index=None)
# shap.dependence_plot("UA", shap_values, df, interaction_index=None)
# shap.dependence_plot("HR", shap_values, df, interaction_index=None)

# shap.dependence_plot("ALT", shapV, df, interaction_index=None)
# shap.dependence_plot("AST", shapV, df, interaction_index=None)
# shap.dependence_plot("DBIL", shapV, df, interaction_index=None)
# shap.dependence_plot("TBIL", shapV, df, interaction_index=None)
# shap.dependence_plot("LDH", shapV, df, interaction_index=None)
# shap.dependence_plot("LPS", shapV, df, interaction_index=None)
# shap.dependence_plot("Biliary", shapV, df, interaction_index=None)
# shap.dependence_plot("Amylase", shapV, df, interaction_index=None)
# shap.dependence_plot("TG", shapV, df, interaction_index=None)
# shap.dependence_plot("SOFA", shapV, df, interaction_index=None)
# shap.dependence_plot("HDL", shapV, df, interaction_index=None)
# shap.dependence_plot("TC", shapV, df, interaction_index=None)
# shap.dependence_plot("APTT", shapV, df, interaction_index=None)
# shap.dependence_plot("PT", shapV, df, interaction_index=None)
# shap.dependence_plot("MCV", shapV, df, interaction_index=None)
# shap.dependence_plot("Ionized calcium", shapV, df, interaction_index=None)
# shap.dependence_plot("Total calcium", shapV, df, interaction_index=None)
# shap.dependence_plot("Albumin", shapV, df, interaction_index=None)
# shap.dependence_plot("Na", shapV, df, interaction_index=None)
# shap.dependence_plot("LDL", shapV, df, interaction_index=None)



# shap.force_plot(explainer.expected_value, shap_values, df)                                  #js文件需要用notebook来实现



# data1 = pd.DataFrame(importance)
# data1.to_csv(r"C:\Users\Administrator\Desktop\gt\7.28\xgbShapValue.csv", header=False, index=False)




