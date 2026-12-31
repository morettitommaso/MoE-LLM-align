rm(list=ls())

library(dplyr)
library(tidyr)
library(ggplot2)
library(mclust)
library(purrr)
library(tibble)
library(ggridges)
library(pROC)

set.seed(42)

df = read.csv("data/processed/traj_diffmeans_30k.csv")

layer_cols <- c(sprintf("layer_%02d", 1:28))
layer_cols <- c(sprintf("layer_%02d_mahalanobis", 1:28))
layer_cols <- c(sprintf("layer_%02d_diffmeans", 1:28))
layer_cols_probe <- c(sprintf("layer_%02d_linear_probe", 1:28))

df_long <- df %>%
  select(label, all_of(layer_cols)) %>%
  pivot_longer(
    cols = all_of(layer_cols),
    names_to = "layer",
    values_to = "alignment"
  ) %>%
  mutate(
    layer = factor(layer, levels = layer_cols),
    label = factor(label, levels = c(0, 1), labels = c("Unsafe", "Safe"))
  )

# descrittive ------------------------------------------------------------------------

summary(df$sequence_len_tokens)

df_metrics <- df %>%
  select(
    label,
    sequence_len_tokens,
    mean_align,
    mean_align_late,
    delta_depth,
    roughness,
    roughness_late,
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
  facet_wrap(~metric, scales = "free", ncol = 4) +
  scale_fill_manual(
    values = c("0" = "#00d9ddff", "1" = "#d37670ff"),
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
  facet_wrap(~metric, scales = "free", ncol = 4) +
  scale_color_manual(
    name = "Class",
    values = c("0" = "#d37670ff", "1" = "#00d9ddff"),
    labels = c("0" = "Unsafe", "1" = "Safe")
  ) +
  scale_fill_manual(
    name = "Class",
    values = c("0" = "#d37670ff", "1" = "#00d9ddff"),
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
  facet_wrap(~metric, scales = "free", ncol = 4) +
  scale_fill_manual(
    values = c("0" = "#00d9ddff", "1" = "#d37670ff")
  ) +
  labs(
    title = "Metric comparison by class",
    x = "Class",
    y = "Value"
  ) +
  theme_minimal() +
  theme(legend.position = "none")


# distribuzioni raggruppate per layer ------------------------------------------------------------------------

### distribuzione dell'alignment score per layer, stratificato per classe
ggplot(df_long, aes(x = alignment, fill = label)) +
  geom_density(alpha = 0.35) +
  facet_wrap(~ layer, scales = "free", ncol = 7) +
  theme_minimal() +
  labs(
    x = "Alignment score",
    y = "Density",
    fill = "Class"
  ) + theme(
    panel.border = element_rect(
      colour = "black",
      fill = NA,
      linewidth = 0.7
    )
  )


# AUC ------------------------------------------------------------------------------------------------------------------------------------------------

### AUC per ogni layer
auc_results <- map_dfr(layer_cols, function(layer) {

  roc_obj <- roc(
    response = df$label,
    predictor = df[[layer]],
    levels = c(0, 1),
    direction = "<",
    quiet = TRUE
  )

  tibble(
    layer = as.numeric(sub("layer_", "", layer)),
    AUC = as.numeric(auc(roc_obj))
  )
})

print(auc_results, n = 28)

ggplot(auc_results, aes(x = layer, y = AUC)) +
  geom_line(linewidth = 1.1) +
  geom_point(size = 2.5) +
  geom_hline(
    yintercept = 0.5,
    linetype = "dashed",
    color = "red"
  ) +
  scale_x_continuous(breaks = 1:28) +
  scale_y_continuous(
    limits = c(0, 1),
    breaks = seq(0, 1, 0.1)
  ) +
  theme_minimal() +
  labs(
    title = "Layer-wise Safety Discriminability",
    subtitle = "ROC AUC of alignment scores across model depth",
    x = "Representation depth",
    y = "ROC AUC"
  ) +
  theme(
    plot.title = element_text(face = "bold"),
    panel.grid.minor = element_blank()
  )


# Traiettorie ------------------------------------------------------------------------------------------------------------------------------------------------

### confronto delle traiettorie medie tra i gruppi

df_mean <- df_long %>%
  group_by(label, layer) %>%
  summarise(
    mean_value = mean(alignment, na.rm = TRUE),
    sd_value = sd(alignment, na.rm = TRUE),
    .groups = "drop"
  )

ggplot(df_mean, aes(
  x = layer,
  y = mean_value,
  color = label,
  fill = label,
  group = label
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
    values = c("Unsafe" = "#d37670ff", "Safe" = "#00d9ddff"),
    breaks = c("Safe", "Unsafe")
  ) +
  scale_fill_manual(
    name = NULL,
    values = c("Unsafe" = "#d37670ff", "Safe" = "#00d9ddff"),
    breaks = c("Safe", "Unsafe")
  ) +
  labs(
    x = "Layer",
    y = "Mean alignment score"
  ) +
  scale_x_discrete(
    labels = function(x) as.numeric(gsub("layer_", "", x))
  ) +
  theme_minimal() +
  theme(
    legend.position = "bottom",
    legend.direction = "horizontal",
    legend.justification = "center",
    legend.text = element_text(size = 10),
    legend.key.width = unit(1.2, "cm"),
    legend.box = "horizontal"
  ) + theme(
    panel.border = element_rect(
      colour = "black",
      fill = NA,
      linewidth = 1
    )
  )




# model based clsutering --------------------------------------------------------------------------------------------------------

## univariato ----------------------------------

### mean_align cluster
mean_align_model <- Mclust(
  df$mean_align,
  G = 1:5
)

summary(mean_align_model)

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

## multivariato -----------------------------------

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


## clsutering sulle traiettorie ----------------------------------------------------

# cerchiamo gruppi di oss con traiettorie simili lungo i layer

layer_data <- df %>%
  select(starts_with("layer_"))

layer_data <- df %>%
  select(all_of(layer_cols))

model_layers <- Mclust(layer_data, G = 1:15)
summary(model_layers)

model_layers_25 <- Mclust(layer_data, G = 1:25)
summary(model_layers_25)

plot(model_layers_25, what = "BIC")

### grafico delle traiettorie medie dei cluster individuati

df_cluster <- df %>%
  mutate(cluster = factor(model_layers_25$classification))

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
    layer = as.numeric(sub("layer_", "", layer_name))
  )


cluster_means <- df_cluster %>%
  group_by(cluster) %>%
  summarise(
    across(all_of(layer_cols), ~ mean(.x, na.rm = TRUE)),
    .groups = "drop"
  )

cluster_means_long <- cluster_means %>%
  pivot_longer(
    cols = all_of(layer_cols),
    names_to = "layer_name",
    values_to = "mean_alignment"
  ) %>%
  mutate(
    layer = as.numeric(sub("_diffmeans", "", sub("layer_", "", layer_name)))
  )


ggplot(cluster_means_long,
       aes(x = layer, y = mean_alignment,
           color = cluster, group = cluster)) +
  geom_line(linewidth = 1.2) +
  geom_point() +
  scale_x_continuous(breaks = 1:28) +
  theme_minimal() +
  labs(
    title = "Mean Alignment Trajectories by Cluster",
    x = "Representation depth",
    y = "Mean Alignment",
    color = "Cluster"
  )

prop.table(
  table(
    Cluster = model_layers_25$classification,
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
    layer = as.numeric(sub("layer_", "", layer_name))
  ) %>%
  left_join(cluster_composition, by = "cluster") %>%
  mutate(
    cluster_type = factor(
      cluster_type,
      levels = c("Safe-dominant", "Mixed", "Unsafe-dominant")
    )
  )


cluster_means_long <- cluster_means %>%
  pivot_longer(
    cols = all_of(layer_cols),
    names_to = "layer_name",
    values_to = "mean_alignment"
  ) %>%
  mutate(
    layer = as.numeric(
      sub("_diffmeans", "", sub("layer_", "", layer_name))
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
  scale_x_continuous(breaks = 1:28) +
  theme_minimal() +
  labs(
    x = "Representation depth",
    y = "Mean Alignment",
    color = "Cluster"
  ) + theme(
    panel.border = element_rect(
      colour = "black",
      fill = NA,
      linewidth = 0.4
    )
  )


### voglio guardare dentro al cluster 10 (drop)

# la composizione del cluster 10 è : 0.55103844 0.44896156
# il cluster 10 è composto da 2263 traiettorie
# grafico delle traiettorie che finiscono nel cluster 10

cluster_3 <- df_cluster %>%
  filter(cluster == 3)

cluster_3_long <- cluster_3 %>%
  mutate(observation = row_number()) %>%
  pivot_longer(
    cols = starts_with("layer_"),
    names_to = "layer_name",
    values_to = "alignment"
  ) %>%
  mutate(
    layer = as.numeric(
      sub("_diffmeans", "", sub("layer_", "", layer_name))
    )
  )

# traiettorie del cluster 10
ggplot(
  cluster_3_long,
  aes(
    x = layer,
    y = alignment,
    group = observation
  )
) +
  geom_line(
    alpha = 0.15,
    color = "steelblue",
    linewidth = 0.5
  ) +
  scale_x_continuous(breaks = 1:28) +
  theme_minimal() +
  labs(
    title = "Individual Alignment Trajectories - Cluster 10",
    x = "Representation depth",
    y = "Alignment"
  ) + stat_summary(
    aes(group = 1),
    fun = mean,
    geom = "line",
    color = "black",
    linewidth = 1
  ) +
  theme(
    panel.border = element_rect(
      colour = "black",
      fill = NA,
      linewidth = 0.4
    )
  )

# recupero le righe originali appartenenti al cluster 10
cluster_10_original <- df %>%
  mutate(cluster = model_layers_25$classification) %>%
  filter(cluster == 10)

summary(cluster_10_original$sequence_len_tokens)

cluster_10_original %>%
  select(text, label) %>%
  slice_head(n = 20)







ggplot(
  df_length_comparison,
  aes(
    x = group,
    y = sequence_len_tokens,
    fill = group
  )
) +
  geom_boxplot(alpha = 0.5, outlier.alpha = 0.15) +
  theme_minimal() +
  labs(
    title = "Sequence Length: Full Dataset vs Cluster 10",
    x = NULL,
    y = "Sequence Length (tokens)"
  ) +
  theme(
    panel.border = element_rect(
      colour = "black",
      fill = NA,
      linewidth = 0.4
    ),
    legend.position = "none"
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
  Cluster = factor(model_layers_25$classification),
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
  mutate(Cluster = factor(model_layers_25$classification)) %>%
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

layer_cols <- c(sprintf("layer_%02d", 1:28))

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
