# YANLIŞ: ölçeklenmemiş veri + yüksek sütun sayısıyla RFE çok yavaş ve yanıltıcı çalışır
rfeSecici = RFE(estimator=LogisticRegression(max_iter=1000), n_features_to_select=10)
rfeSecici.fit(olcekSizVeri200Sutun, hedef)