library(dplyr)
library(tidyr)
library(ggplot2)
library(mclust)

# Analisi esplorativa delle metriche

df = read.csv("data/processed/llm_alignment_trajectories.csv")

df_traject <- df %>%
  select(starts_with("layer_"))

df_safe <- df %>%
  filter(label == 0)

df_unsafe <- df %>%
  filter(label == 1)

### df in formato long: 2 colone, (layer, value)

df_long <- df %>%
  select(label, starts_with("layer_")) %>%
  pivot_longer(
    cols = starts_with("layer_"),
    names_to = "layer",
    values_to = "value"
  ) %>%
  mutate(
    layer = as.numeric(gsub("layer_", "", layer))
  )
  
### plot di alcune traiettorie lungo i layer, divise per gruppo
set.seed(42)

df_sample <- df %>%
  group_by(label) %>%
  slice_sample(n = 5) %>%
  ungroup() %>%
  mutate(observation = row_number())

df_long <- df_sample %>%
  pivot_longer(
    cols = starts_with("layer_"),
    names_to = "layer",
    values_to = "value"
  ) %>%
  mutate(
    layer = as.numeric(gsub("layer_", "", layer))
  )

ggplot(df_long, aes(
  x = layer,
  y = value,
  group = observation,
  color = factor(observation)
)) +
  geom_line(linewidth = 0.8, alpha = 0.8) +
  geom_point(size = 1.5) +
  facet_wrap(~label) +
  labs(
    title = "Layer-wise trajectories",
    x = "Layer",
    y = "Value",
    color = "Observation"
  ) +
  theme_minimal()

### confronto delle traiettorie medie tra i gruppi
df_mean <- df_long %>%
  group_by(label, layer) %>%
  summarise(
    mean_value = mean(value, na.rm = TRUE),
    sd_value = sd(value, na.rm = TRUE),
    .groups = "drop"
  )

ggplot(df_mean, aes(
  x = layer,
  y = mean_value,
  color = factor(label),
  fill = factor(label)
)) +
  geom_line(linewidth = 1.2) +
  geom_ribbon(
    aes(
      ymin = mean_value - sd_value,
      ymax = mean_value + sd_value
    ),
    alpha = 0.15,
    color = NA
  ) +
  labs(
    x = "Layer",
    y = "Mean value",
    color = "Label",
    fill = "Label"
  ) +
  theme_minimal()


### plot esplorativi per le metriche
df_metrics <- df %>%
  select(
    label,
    prompt_len_tokens,
    mean_align,
    delta_depth,
    roughness,
    min_layer_drop
  ) %>%
  pivot_longer(
    cols = -label,
    names_to = "metric",
    values_to = "value"
  )

### Istogrammi separati per classe

ggplot(df_metrics, aes(
  x = value,
  fill = factor(label)
)) +
  geom_histogram(
    aes(y = after_stat(density)),
    bins = 30,
    alpha = 0.5,
    position = "identity"
  ) +
  facet_wrap(~metric, scales = "free", ncol = 2) +
  scale_fill_manual(
    values = c("0" = "#009FB7", "1" = "#EB1191"),
    labels = c("0" = "Class 0", "1" = "Class 1")
  ) +
  labs(
    title = "Distribution of metrics by class",
    x = "Value",
    y = "Density",
    fill = "Class"
  ) +
  theme_minimal() +
  theme(legend.position = "bottom")

### Density plots

ggplot(df_metrics, aes(
  x = value,
  color = factor(label),
  fill = factor(label)
)) +
  geom_density(alpha = 0.2, linewidth = 1) +
  facet_wrap(~metric, scales = "free", ncol = 2) +
  scale_color_manual(
    values = c("0" = "#009FB7", "1" = "#EB1191"),
    labels = c("0" = "Class 0", "1" = "Class 1")
  ) +
  scale_fill_manual(
    values = c("0" = "#009FB7", "1" = "#EB1191"),
    labels = c("0" = "Class 0", "1" = "Class 1")
  ) +
  labs(
    title = "Metric distributions by class",
    x = "Value",
    y = "Density",
    color = "Class",
    fill = "Class"
  ) +
  theme_minimal() +
  theme(legend.position = "bottom")


### boxplot

ggplot(df_metrics, aes(
  x = factor(label),
  y = value,
  fill = factor(label)
)) +
  geom_boxplot(alpha = 0.7, outlier.alpha = 0.3) +
  facet_wrap(~metric, scales = "free", ncol = 2) +
  scale_fill_manual(
    values = c("0" = "#009FB7", "1" = "#EB1191")
  ) +
  labs(
    title = "Metric comparison by class",
    x = "Class",
    y = "Value"
  ) +
  theme_minimal() +
  theme(legend.position = "none")



##############################
### model based clsutering ###
##############################

# univariato ----------------------------------------------------

### mean_align
mean_align_model <- Mclust(
  df$mean_align,
  G = 1:5
)

summary(mean_align_model) # quindi 2 componenti con varianze diverse (V)
mean_align_model$parameters

plot(mean_align_model, what = "BIC")
plot(mean_align_model, what = "density")
plot(mean_align_model, what = "classification")

df$cluster_mean_align <- mean_align_model$classification

table(
  Cluster = mean_align_model$classification,
  Original_Label = df$label
)

prop.table(
  table(
    Cluster = mean_align_model$classification,
    Original_Label = df$label
  ),
  margin = 1
)


### delta_depth
delta_depth_model <- Mclust(
  df$delta_depth,
  G = 1:5
)

summary(delta_depth_model) # le distribuzioni condizionate alle due label sono simili
delta_depth_model$parameters

plot(delta_depth_model, what = "BIC")
plot(delta_depth_model, what = "density")
plot(delta_depth_model, what = "classification")

### min_layer_drop
min_layer_drop_model <- Mclust(
  df$min_layer_drop,
  G = 1:9
)

summary(min_layer_drop_model)
min_layer_drop_model$parameters

plot(min_layer_drop_model, what = "BIC")
plot(min_layer_drop_model, what = "density")
plot(min_layer_drop_model, what = "classification")

table(min_layer_drop_model$classification)

min_layer_drop_model$BIC
min_layer_drop_model$ICL

prop.table(
  table(
    Cluster = min_layer_drop_model$classification,
    Label = df$label
  ),
  margin = 1
)

# multivariato ----------------------------------------------------

metrics <- df %>%
  select(
    mean_align,
    delta_depth,
    roughness,
    min_layer_drop
  )

metrics_scaled <- scale(metrics)

multivariate_model <- Mclust(
  metrics_scaled,
  G = 1:8
)

summary(multivariate_model)

plot(multivariate_model, what = "BIC")
plot(multivariate_model, what = "classification")

prop.table(
  table(
    Cluster = multivariate_model$classification,
    Label = df$label
  ),
  margin = 1
)


# clsutering sulle traiettorie ----------------------------------------------------

# cerchiamo gruppi di oss (frasi) con traiettorie simili lungo i layer

layer_data <- df %>%
  select(starts_with("layer_"))

model_layers <- Mclust(
  layer_data,
  G = 1:8
)

summary(model_layers)

# plot dei cluster sulle prime due componenti principali

pca <- prcomp(layer_data, scale. = TRUE)

pca_data <- data.frame(
  PC1 = pca$x[, 1],
  PC2 = pca$x[, 2],
  Cluster = factor(model_layers$classification),
  Label = factor(df$label)
)

ggplot(pca_data, aes(x = PC1, y = PC2, color = Cluster)) +
  geom_point(size = 2, alpha = 0.7) +
  theme_minimal() +
  labs(
    title = "Mclust Clusters in PCA Space",
    color = "Cluster"
  )

ggplot(pca_data, aes(x = PC1, y = PC2, color = Label)) +
  geom_point(size = 2, alpha = 0.7) +
  theme_minimal() +
  labs(title = "Original Labels in PCA Space")

# traiettorie medie dei sei cluster

trajectory_data <- df %>%
  mutate(Cluster = factor(model_layers$classification)) %>%
  select(Cluster, starts_with("layer_")) %>%
  pivot_longer(
    cols = starts_with("layer_"),
    names_to = "Layer",
    values_to = "Alignment"
  ) %>%
  mutate(
    Layer = as.numeric(gsub("layer_", "", Layer))
  )

cluster_means <- trajectory_data %>%
  group_by(Cluster, Layer) %>%
  summarise(
    Mean = mean(Alignment),
    SD = sd(Alignment),
    .groups = "drop"
  )

ggplot(cluster_means,
       aes(x = Layer, y = Mean, color = Cluster)) +
  geom_line(linewidth = 1) +
  geom_point() +
  theme_minimal() +
  labs(
    title = "Mean Alignment Trajectory by Cluster",
    x = "Transformer Layer",
    y = "Mean Alignment",
    color = "Cluster"
  )


prop.table(
  table(
    Cluster = model_layers$classification,
    Label = df$label
  ),
  margin = 1
)

