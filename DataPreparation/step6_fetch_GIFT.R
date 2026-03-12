#!/usr/bin/env Rscript

library(GIFT)
library(tidyverse)


# Configuration
trait_ids <- c("1.2.1")
allergen_path <- "data/allergen_data_explicit.csv"
trait_meta_path <- "data/GIFT/trait_meta.csv"
output_path <- "data/GIFT/species_traits.csv"

dir.create(dirname(trait_meta_path), recursive = TRUE, showWarnings = FALSE)
if (!file.exists(trait_meta_path)) {
  GIFT::GIFT_traits_meta() %>% readr::write_csv(trait_meta_path, na = "")
}

# Load and prepare trait metadata
trait_meta <- readr::read_csv(trait_meta_path, show_col_types = FALSE) %>%
  filter(Lvl3 %in% trait_ids) %>%
  select(trait_ID = Lvl3, trait_category = Category, trait_group = Trait1,
         trait_name = Trait2, trait_units = Units, trait_type = type)

# Extract explicit species from allergen data
explicit_species <- readr::read_csv(allergen_path, show_col_types = FALSE) %>%
  filter(EXPLICIT == 1, !is.na(species_name), species_name != "") %>%
  transmute(
    species_name = str_squish(species_name),
    genus = word(species_name, 1),
    epithet = word(species_name, 2)
  ) %>%
  filter(genus != "", epithet != "") %>%
  distinct()

# Local matching with GIFT species database
gift_species <- GIFT::GIFT_species() %>%
  as_tibble() %>%
  transmute(
    work_ID = as.character(work_ID),
    gift_species = str_squish(work_species),
    gift_author = work_author
  ) %>%
  distinct(gift_species, .keep_all = TRUE)

matched_exact <- explicit_species %>%
  left_join(gift_species, by = c("species_name" = "gift_species")) %>%
  mutate(
    gift_species = if_else(is.na(work_ID), NA_character_, species_name),
    matched = is.na(work_ID) | NA,
    resolved = is.na(work_ID) | NA,
    accepted = is.na(work_ID) | NA,
    overallscore = if_else(is.na(work_ID), NA_real_, 1),
    epithetscore = if_else(is.na(work_ID), NA_real_, 1)
  )

# Fallback lookup for unmatched species
unmatched <- matched_exact %>% filter(is.na(work_ID)) %>%
  select(species_name, genus, epithet)

matched_fallback <- if (nrow(unmatched) > 0) {
  lookup_fn <- function(sp, gen, epi) {
    tryCatch(
      tibble::as_tibble(GIFT::GIFT_species_lookup(gen, epi, FALSE)) %>%
        mutate(input_species_name = sp, input_genus = gen, input_epithet = epi),
      error = function(e) tibble()
    )
  }
  purrr::pmap_dfr(unmatched, lookup_fn) %>%
    filter(!is.na(work_ID), !is.na(work_species)) %>%
    arrange(input_species_name, desc(accepted), desc(resolved), desc(matched),
            desc(overallscore), desc(epithetscore)) %>%
    group_by(input_species_name) %>%
    slice_head(n = 1) %>%
    ungroup() %>%
    transmute(species_name = input_species_name, genus = input_genus,
              epithet = input_epithet, work_ID = as.character(work_ID),
              gift_species = work_species, gift_author = work_author,
              matched, resolved, accepted, overallscore, epithetscore)
} else {
  tibble(species_name = character(), genus = character(), epithet = character(),
         work_ID = character(), gift_species = character(), gift_author = character(),
         matched = logical(), resolved = logical(), accepted = logical(),
         overallscore = numeric(), epithetscore = numeric())
}

matched_species <- matched_exact %>%
  filter(!is.na(work_ID)) %>%
  bind_rows(matched_fallback)

# Fetch and reshape traits
trait_values <- GIFT::GIFT_traits(trait_IDs = trait_ids) %>%
  as_tibble() %>%
  mutate(work_ID = as.character(work_ID)) %>%
  semi_join(matched_species %>% select(work_ID) %>% distinct(), by = "work_ID") %>%
  pivot_longer(
    matches("^(trait_value|agreement|cv|n|references)_"),
    names_to = c(".value", "trait_ID"),
    names_pattern = "^(trait_value|agreement|cv|n|references)_(.+)$"
  ) %>%
  {if (!"cv" %in% names(.)) mutate(., cv = NA_real_) else .}

# Final output: wide format with species and traits as columns
species_traits <- matched_species %>%
  select(work_ID, species_name) %>%
  left_join(trait_values %>% select(work_ID, trait_ID, trait_value), by = "work_ID") %>%
  left_join(trait_meta %>% select(trait_ID, trait_name), by = "trait_ID") %>%
  select(species_name, trait_name, trait_value) %>%
  pivot_wider(names_from = trait_name, values_from = trait_value) %>%
  arrange(species_name)

readr::write_csv(species_traits, output_path, na = "")
