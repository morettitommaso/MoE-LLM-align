library(dplyr)
library(tidyr)
library(ggplot2)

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