# DOĞRU: önce ölçekleme, sonra makul sütun sayısıyla RFE
olcekliVeri = StandardScaler().fit_transform(veri200Sutun)
rfeSecici = RFE(
    estimator=LogisticRegression(max_iter=1000), n_features_to_select=10, step=5
)
rfeSecici.fit(olcekliVeri, hedef)