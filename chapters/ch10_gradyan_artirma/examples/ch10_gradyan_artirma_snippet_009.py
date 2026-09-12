# Yanlis: num_leaves, max_depth ile tutarsiz -> derinlik siniri etkisiz kalir
model = LGBMClassifier(max_depth=5, num_leaves=500)