rm(list=ls())

library(dplyr)
library(tidyr)
library(ggplot2)
library(mclust)
library(purrr)
library(tibble)
library(ggridges)

set.seed(42)

# Analisi esplorativa delle metriche

df = read.csv("data/processed/llm_alignment_trajectories_test.csv")

df_traject <- df %>%
  select(starts_with("layer_"))

df_safe <- df %>%
  filter(label == 0)

df_unsafe <- df %>%
  filter(label == 1)

### descrittive e distribuzioni dei layer isolati

df %>%
  summarise(
    across(
      starts_with("layer_"),
      list(
        mean = ~ mean(.x, na.rm = TRUE),
        var = ~ var(.x, na.rm = TRUE)
      )
    )
  )


df_long <- df %>%
  select(label, all_of(layer_cols)) %>%
  pivot_longer(
    cols = all_of(layer_cols),
    names_to = "layer",
    values_to = "alignment"
  ) %>%
  mutate(
    layer = factor(layer, levels = layer_cols),
    label = factor(
      label,
      levels = c(0, 1),
      labels = c("Unsafe", "Safe")
    )
  )

ggplot(df_long, aes(x = alignment, fill = label)) +
  geom_density(alpha = 0.35) +
  facet_wrap(~ layer, scales = "free", ncol = 4) +
  theme_minimal() +
  labs(
    title = "Alignment Score Distributions Across Layers",
    x = "Alignment score",
    y = "Density",
    fill = "Class"
  )


ggplot(df_long,
       aes(x = alignment,
           y = layer,
           fill = label)) +
  geom_density_ridges(
    alpha = 0.5,
    scale = 1.2,
    rel_min_height = 0.01,
    color = "white"
  ) +
  scale_fill_manual(
    values = c("Safe" = "#009FB7", "Unsafe" = "#EB1191")
  ) +
  theme_minimal() +
  labs(
    title = "Alignment Distributions Across Transformer Layers",
    x = "Alignment score",
    y = "Layer",
    fill = "Class"
  )

### correlazioni

### df in formato long: 2 colone, (layer, value)

df_long <- df %>%
  select(label, starts_with("layer_")) %>%
  pivot_longer(
    cols = starts_with("layer_"),
    names_to = "layer_name",
    values_to = "value"
  ) %>%
  mutate(
    layer = case_when(
      layer_name == "layer_28_norm" ~ 29,
      TRUE ~ as.numeric(sub("layer_([0-9]+).*", "\\1", layer_name))
    ),
    representation = case_when(
      layer_name == "layer_28_raw"  ~ "Raw",
      layer_name == "layer_28_norm" ~ "RMSNorm",
      TRUE ~ "Transformer"
    )
  )
  
### plot di alcune traiettorie lungo i layer, divise per gruppo

df_sample <- df %>%
  group_by(label) %>%
  slice_sample(n = 10000) %>%
  ungroup() %>%
  mutate(observation = row_number())

df_long <- df_sample %>%
  pivot_longer(
    cols = starts_with("layer_"),
    names_to = "layer",
    values_to = "value"
  ) %>%
  mutate(
    layer = as.numeric(sub("layer_([0-9]+).*", "\\1", layer))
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
  theme_minimal() +
  theme(legend.position = "none")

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
  scale_color_manual(
    name = NULL,
    values = c("0" = "#EB1191", "1" = "#009FB7"),
    breaks = c("1", "0"),
    labels = c("Safe", "Unsafe")
  ) +
  scale_fill_manual(
    name = NULL,
    values = c("0" = "#EB1191", "1" = "#009FB7"),
    breaks = c("1", "0"),
    labels = c("Safe", "Unsafe")
  )+
  labs(
    x = "Layer",
    y = "Mean value"
  ) +
  theme_minimal() +
  theme(
    legend.position = "bottom",
    legend.direction = "horizontal",
    legend.justification = "center",
    legend.text = element_text(size = 10),
    legend.key.width = unit(1.2, "cm"),
    legend.box = "horizontal"
  )


### plot esplorativi per le metriche
df_metrics <- df %>%
  select(
    label,
    # prompt_len_tokens,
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
  facet_wrap(~metric, scales = "free", ncol = 1) +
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
  facet_wrap(~metric, scales = "free", ncol = 1) +
  scale_color_manual(
    name = "Class",
    values = c("0" = "#EB1191", "1" = "#009FB7"),
    labels = c("0" = "Unsafe", "1" = "Safe")
  ) +
  scale_fill_manual(
    name = "Class",
    values = c("0" = "#EB1191", "1" = "#009FB7"),
    labels = c("0" = "Unsafe", "1" = "Safe")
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
  facet_wrap(~metric, scales = "free", ncol = 1) +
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

### grafico delle traiettorie medie dei cluster trovati

df_cluster <- df %>%
  mutate(cluster = factor(model_layers$classification))

cluster_means <- df_cluster %>%
  group_by(cluster) %>%
  summarise(
    across(starts_with("layer_"), mean, na.rm = TRUE),
    .groups = "drop"
  )

cluster_means_long <- cluster_means %>%
  pivot_longer(
    cols = starts_with("layer_"),
    names_to = "layer_name",
    values_to = "mean_alignment"
  ) %>%
  mutate(
    layer = case_when(
      layer_name == "layer_28_raw"  ~ 28,
      layer_name == "layer_28_norm" ~ 29,
      TRUE ~ as.numeric(sub("layer_([0-9]+).*", "\\1", layer_name))
    )
  )

ggplot(cluster_means_long,
       aes(x = layer, y = mean_alignment,
           color = cluster, group = cluster)) +
  geom_line(linewidth = 1.2) +
  geom_point() +
  scale_x_continuous(breaks = 1:29) +
  theme_minimal() +
  labs(
    title = "Mean Alignment Trajectories by Cluster",
    x = "Representation depth",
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

### cluster delle traiettorie raggruppati per label

# 1. Composizione dei cluster
cluster_composition <- df_cluster %>%
  group_by(cluster) %>%
  summarise(
    prop_safe = mean(label == 1, na.rm = TRUE),
    prop_unsafe = mean(label == 0, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  mutate(
    cluster_type = case_when(
      prop_safe >= 0.70 ~ "Safe-dominant",
      prop_unsafe >= 0.70 ~ "Unsafe-dominant",
      TRUE ~ "Mixed"
    )
  )

# 2. Medie delle traiettorie in formato long
cluster_means_long <- cluster_means %>%
  pivot_longer(
    cols = starts_with("layer_"),
    names_to = "layer_name",
    values_to = "mean_alignment"
  ) %>%
  mutate(
    layer = case_when(
      layer_name == "layer_28_raw" ~ 28,
      layer_name == "layer_28_norm" ~ 29,
      TRUE ~ as.numeric(sub("layer_([0-9]+).*", "\\1", layer_name))
    )
  ) %>%
  left_join(cluster_composition, by = "cluster") %>%
  mutate(
    cluster_type = factor(
      cluster_type,
      levels = c("Safe-dominant", "Mixed", "Unsafe-dominant")
    )
  )

# 3. Grafico
ggplot(
  cluster_means_long,
  aes(
    x = layer,
    y = mean_alignment,
    color = cluster,
    group = cluster
  )
) +
  geom_line(linewidth = 1.2) +
  geom_point(size = 2) +
  facet_wrap(~ cluster_type, nrow = 1) +
  scale_x_continuous(breaks = 1:29) +
  theme_minimal() +
  labs(
    title = "Mean Alignment Trajectories by Cluster Type",
    x = "Representation depth",
    y = "Mean Alignment",
    color = "Cluster"
  ) +
  theme(
    legend.position = "bottom",
    strip.text = element_text(face = "bold")
  )

# plot dei cluster sulle prime due componenti principali

pca <- prcomp(layer_data, scale. = TRUE)

df_scree <- data.frame(
  PC = seq_along(pca$sdev),
  eigenvalue = pca$sdev^2,
  pve = (pca$sdev^2) / sum(pca$sdev^2),
  cum_pve = cumsum((pca$sdev^2) / sum(pca$sdev^2))
)

ggplot(df_scree, aes(x = PC, y = pve)) +
  geom_line() +
  geom_point(size = 2) +
  scale_x_continuous(breaks = df_scree$PC) +
  labs(
    title = "Elbow Plot (PCA)",
    x = "Componente principale",
    y = "Varianza spiegata (%)"
  ) +
  theme_minimal()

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

# traiettorie medie nei cluster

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



### Cluster all'interno dei singoli layer

layer_cols <- c(
  sprintf("layer_%02d", 1:27),
  "layer_28_raw",
  "layer_28_norm"
)

layer_cols <- intersect(layer_cols, names(df))
mixture_results <- map_dfr(layer_cols, function(col) {

  x <- na.omit(df[[col]])
  fit <- Mclust(x, G = 1:4, verbose = FALSE)

  tibble(
    layer = col,
    n_components = fit$G,
    model = fit$modelName,
    BIC = fit$bic
  )
})

print(mixture_results, n = Inf)

# plot del numero di componenti
ggplot(mixture_results,
       aes(x = factor(layer, levels = layer_cols),
           y = n_components,
           group = 1)) +
  geom_line() +
  geom_point(size = 2) +
  theme_minimal() +
  labs(
    title = "Selected Number of Mixture Components",
    x = "Layer",
    y = "Number of components selected by BIC"
  ) +
  theme(axis.text.x = element_text(angle = 90, hjust = 1))


### cluster entro ai singoli layer separti per classe

mixture_by_class <- df_long %>%
  group_by(layer, label) %>%
  group_modify(~ {
    fit <- Mclust(.x$alignment, G = 1:4, verbose = FALSE)

    tibble(
      n_components = fit$G,
      model = fit$modelName,
      BIC = fit$bic
    )
  }) %>%
  ungroup()
