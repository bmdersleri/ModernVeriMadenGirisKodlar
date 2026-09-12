# Dogru: once StandardScaler ile olcekleme yapilir, sonra egitim yapilir
olcekleyici = StandardScaler()
X_egitim_olcekli = olcekleyici.fit_transform(X_egitim)
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_egitim_olcekli, y_egitim)