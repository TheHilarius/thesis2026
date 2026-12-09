suppressPackageStartupMessages(library(tidyverse))
# Working directory setup
set_working_directory <- function() {
  current_user <- Sys.info()[["user"]]
  
  if (current_user == "olive") {
    setwd("C:/Users/olive/Documents/R/thesis2026")
  } else if (current_user == "mj607") {
    setwd("//wsl$/Ubuntu/home/hilarius/projects/thesis2026")
  } else if (current_user == "hilarius") {
    setwd("/home/hilarius/projects/thesis2026")
  } else if (file.exists("src/pipeline/r/functions.R")) {
    # Unknown machine/user, but cwd already looks like the project root
    # (e.g. WSL/conda runs) — stay where we are instead of stopping.
    message("Unknown user '", current_user, "'; staying in ", getwd())
  } else {
    stop("Unknown user. Please set working directory manually.")
  }
  
  cat("Working directory set to:", getwd(), "\n")
}

# ============================================================================
# PACKAGE MANAGEMENT
# ============================================================================

load_required_packages <- function(packages) {
  
  # Check and install CRAN packages
  # Separate Bioconductor packages
  bioc_packages <- c("Biostrings")
  cran_packages <- setdiff(packages, bioc_packages)
  
  # Install CRAN packages if missing
  for (pkg in cran_packages) {
    if (!requireNamespace(pkg, quietly = TRUE)) {
      cat("Installing", pkg, "...\n")
      install.packages(pkg, dependencies = TRUE)
    }
  }
  
  # Install Bioconductor packages if missing
  for (pkg in intersect(packages, bioc_packages)) {
    if (!requireNamespace(pkg, quietly = TRUE)) {
      cat("Installing", pkg, "from Bioconductor...\n")
      if (!requireNamespace("BiocManager", quietly = TRUE)) {
        install.packages("BiocManager")
      }
      BiocManager::install(pkg)
    }
  }
  
  # Load all packages
  for (pkg in packages) {
    library(pkg, character.only = TRUE)
  }
  
  cat("✓ All packages loaded\n")
}

# Clean column names
clean_names <- function(x) {
  x |>
    str_replace_all("\\.\\.\\.", "_") |>
    str_replace_all("\\.", "_") |>
    str_replace_all("-", "_") |>
    str_replace_all(" ", "_") |>
    str_to_lower()
}

# Read FASTA file into dataframe
read_fasta_df <- function(filepath) {
  if (!file.exists(filepath)) {
    stop("FASTA file not found: ", filepath)
  }
  
  lines     <- readLines(filepath)
  header_idx <- grep("^>", lines)
  headers   <- lines[header_idx]
  sequences <- vector("character", length(header_idx))
  
  for (i in seq_along(header_idx)) {
    start        <- header_idx[i] + 1
    end          <- if (i < length(header_idx)) header_idx[i + 1] - 1 else length(lines)
    sequences[i] <- paste(lines[start:end], collapse = "")
  }
  
  tibble(header = headers, sequence = sequences)
}

# Extract flanking regions around a peptide in a protein sequence
extract_flanks_safe <- function(peptide, protein_seq, flank_size = 8) {
  if (is.na(peptide) || is.na(protein_seq) || peptide == "" || protein_seq == "") {
    return(list(
      n_flank = NA_character_, c_flank = NA_character_,
      full_context = NA_character_, start = NA_integer_,
      end = NA_integer_, found = FALSE
    ))
  }
  
  match_pos <- regexpr(peptide, protein_seq, fixed = TRUE)
  
  if (match_pos == -1) {
    return(list(
      n_flank = NA_character_, c_flank = NA_character_,
      full_context = NA_character_, start = NA_integer_,
      end = NA_integer_, found = FALSE
    ))
  }
  
  pep_start   <- as.integer(match_pos)
  pep_length  <- nchar(peptide)
  pep_end     <- pep_start + pep_length - 1
  prot_length <- nchar(protein_seq)
  
  n_flank_start <- max(1, pep_start - flank_size)
  n_flank_end   <- pep_start - 1
  n_flank       <- if (n_flank_end >= n_flank_start) substr(protein_seq, n_flank_start, n_flank_end) else ""
  n_flank_padded <- paste0(strrep("X", flank_size - nchar(n_flank)), n_flank)
  
  c_flank_start <- pep_end + 1
  c_flank_end   <- min(prot_length, pep_end + flank_size)
  c_flank       <- if (c_flank_end >= c_flank_start) substr(protein_seq, c_flank_start, c_flank_end) else ""
  c_flank_padded <- paste0(c_flank, strrep("X", flank_size - nchar(c_flank)))
  
  list(
    n_flank      = n_flank_padded,
    c_flank      = c_flank_padded,
    full_context = paste0(n_flank_padded, peptide, c_flank_padded),
    start        = pep_start,
    end          = pep_end,
    found        = TRUE
  )
}

# Add flanking regions to a dataframe of peptides
add_flanking_regions <- function(df, df_fasta, flank_size = 8) {
  seq_lookup <- setNames(df_fasta$sequence, df_fasta$uniprot_id)
  
  df |>
    mutate(row_id = row_number()) |>
    rowwise() |>
    mutate(
      protein_seq = seq_lookup[uniprot_id],
      flank_data  = list(extract_flanks_safe(peptide, protein_seq, flank_size))
    ) |>
    ungroup() |>
    mutate(
      n_flank       = map_chr(flank_data, ~ .x$n_flank),
      c_flank       = map_chr(flank_data, ~ .x$c_flank),
      full_context  = map_chr(flank_data, ~ .x$full_context),
      start         = map_int(flank_data, ~ as.integer(.x$start)),
      end           = map_int(flank_data, ~ as.integer(.x$end)),
      peptide_found = map_lgl(flank_data, ~ .x$found)
    ) |>
    select(-protein_seq, -flank_data, -row_id)
}

# Generate all k-mers from a protein sequence
generate_kmers <- function(seq, uid, lengths = 8:14) {
  seq_length  <- nchar(seq)
  all_peptides <- list()
  
  for (k in lengths) {
    if (seq_length < k) next
    
    starts   <- 1:(seq_length - k + 1)
    peptides <- vapply(starts, function(i) substr(seq, i, i + k - 1), character(1))
    
    all_peptides[[as.character(k)]] <- tibble(
      peptide    = peptides,
      start      = starts,
      end        = starts + k - 1,
      uniprot_id = uid,
      pep_length = as.integer(k)
    )
  }
  
  bind_rows(all_peptides)
}

# Check if a peptide exists in a protein sequence
verify_peptide_in_protein <- function(peptide, uniprot_id, df_fasta) {
  prot_seq <- df_fasta$sequence[df_fasta$uniprot_id == uniprot_id]
  if (length(prot_seq) == 0) return(FALSE)
  any(grepl(peptide, prot_seq, fixed = TRUE))
}

# Parse NetMHCpan web text output
parse_netmhcpan_web_txt <- function(txt_file) {
  stopifnot(file.exists(txt_file))
  
  lines <- readLines(txt_file, warn = FALSE)
  
  data_lines <- lines[
    grepl("^\\s*\\d+\\s+", lines) &
      !grepl("^-{5,}", lines) &
      !grepl("^\\s*Pos\\s+MHC\\s+", lines)
  ]
  
  if (length(data_lines) == 0) {
    stop("No data lines found. Are you sure this is the NetMHCpan web .txt output?")
  }
  
  fields <- strsplit(trimws(data_lines), "\\s+")
  
  parse_row <- function(x) {
    score_idx    <- which(grepl("^\\d*\\.\\d+$", x) | grepl("^\\d+\\.\\d+$", x))
    id_candidates <- which(grepl("^(sp|tr)_.+", x) | grepl("^[A-Za-z0-9]+_[A-Za-z0-9]+", x))
    
    if (length(id_candidates) == 0) {
      if (length(score_idx) == 0) return(NULL)
      identity_idx <- score_idx[1] - 1
      score_idx    <- score_idx[1]
    } else {
      if (length(score_idx) == 0) return(NULL)
      score_first  <- score_idx[1]
      identity_idx <- max(id_candidates[id_candidates < score_first], na.rm = TRUE)
      score_idx    <- score_first
    }
    
    identity         <- x[identity_idx]
    rest             <- x[(identity_idx + 1):length(x)]
    nums             <- suppressWarnings(as.numeric(rest))
    numeric_positions <- which(!is.na(nums))
    
    score    <- if (length(numeric_positions) >= 1) nums[numeric_positions[1]] else NA_real_
    rank     <- if (length(numeric_positions) >= 2) nums[numeric_positions[2]] else NA_real_
    ba_score <- if (length(numeric_positions) >= 3) nums[numeric_positions[3]] else NA_real_
    ba_rank  <- if (length(numeric_positions) >= 4) nums[numeric_positions[4]] else NA_real_
    aff_nm   <- if (length(numeric_positions) >= 5) nums[numeric_positions[5]] else NA_real_
    
    bindlevel <- NA_character_
    if (length(numeric_positions) >= 5) {
      after_aff_idx <- numeric_positions[5] + 1
      if (after_aff_idx <= length(rest)) {
        bind_tokens <- rest[after_aff_idx:length(rest)]
        if (length(bind_tokens) > 0) bindlevel <- paste(bind_tokens, collapse = " ")
      }
    }
    
    data.frame(
      Pos = as.integer(x[1]), MHC = x[2], Peptide = x[3], Core = x[4],
      Identity = identity, Score = score, Rank = rank,
      BA_score = ba_score, BA_rank = ba_rank, Aff_nm = aff_nm,
      BindLevel = bindlevel, stringsAsFactors = FALSE
    )
  }
  
  rows <- lapply(fields, parse_row)
  rows <- rows[!vapply(rows, is.null, logical(1))]
  
  if (length(rows) == 0) {
    stop("Failed to parse any rows. Please check the input file format.")
  }
  
  df <- do.call(rbind, rows)
  df$Protein <- sub("^sp\\|([^|]+)\\|([^\\s]+)$", "sp_\\1_\\2", df$Identity)
  df$Protein <- sub("^tr\\|([^|]+)\\|([^\\s]+)$", "tr_\\1_\\2", df$Protein)
  df
}

# Export epitopes to file
export_epitopes <- function(data, file, separator = c("comma", "newline"),
                            unique_only = TRUE, sort_output = FALSE) {
  separator <- match.arg(separator)
  epitopes  <- data |> pull(epitope)
  
  if (unique_only)  epitopes <- unique(epitopes)
  if (sort_output)  epitopes <- sort(epitopes)
  
  if (separator == "comma") {
    write_lines(str_c(epitopes, collapse = ","), file)
  } else {
    write_lines(epitopes, file)
  }
  
  invisible(epitopes)
}

# Validate flanking regions
validate_flanking_regions <- function(df, df_fasta) {
  results <- list(
    total_rows         = nrow(df),
    peptides_found     = sum(df$peptide_found, na.rm = TRUE),
    peptides_not_found = sum(!df$peptide_found, na.rm = TRUE)
  )
  
  df <- df |>
    mutate(
      expected_length = 8 + pep_length + 8,
      actual_length   = nchar(full_context),
      length_ok       = expected_length == actual_length,
      extracted_peptide = substr(full_context, 9, 9 + pep_length - 1),
      peptide_matches = peptide == extracted_peptide
    )
  
  results$correct_lengths          <- sum(df$length_ok, na.rm = TRUE)
  results$incorrect_lengths        <- sum(!df$length_ok, na.rm = TRUE)
  results$peptide_position_correct <- sum(df$peptide_matches, na.rm = TRUE)
  results$peptide_position_incorrect <- sum(!df$peptide_matches, na.rm = TRUE)
  
  cat("\n=== Flanking Region Validation ===\n")
  cat("Total rows:                 ", results$total_rows, "\n")
  cat("Peptides found:             ", results$peptides_found, "\n")
  cat("Peptides not found:         ", results$peptides_not_found, "\n")
  cat("Correct context lengths:    ", results$correct_lengths, "\n")
  cat("Incorrect context lengths:  ", results$incorrect_lengths, "\n")
  cat("Peptide at correct position:", results$peptide_position_correct, "\n")
  cat("Peptide at wrong position:  ", results$peptide_position_incorrect, "\n")
  
  invisible(results)
}

# ============================================================================
# VALIDATE AND FIX PEPTIDE POSITIONS
# ============================================================================

validate_and_fix_positions <- function(data,
                                       sequence_col = "sequence",
                                       peptide_col = "peptide",
                                       start_col = "start",
                                       end_col = "end") {
  #' Validate peptide positions and attempt to fix mismatches
  #' 
  #' @description
  #' This function checks if the peptide at the given start/end position
  #' matches the reported peptide. If not, it searches for the peptide
  #' in the protein sequence and corrects the position.
  #' 
  #' @param data Data frame with merged epitope and protein data
  #' @param sequence_col Column name for protein sequence
  #' @param peptide_col Column name for peptide sequence
  #' @param start_col Column name for start position
  #' @param end_col Column name for end position
  #' 
  #' @return Data frame with validated/fixed positions and status columns
  
  data %>%
    mutate(
      # Store original positions for reference
      start_original = .data[[start_col]],
      end_original = .data[[end_col]],
      
      # Get protein length
      protein_length = nchar(.data[[sequence_col]]),
      
      # Extract peptide at reported position
      extracted_at_position = if_else(
        !is.na(.data[[sequence_col]]) & 
          .data[[start_col]] >= 1 & 
          .data[[end_col]] <= protein_length,
        substr(.data[[sequence_col]], .data[[start_col]], .data[[end_col]]),
        NA_character_
      ),
      
      # Check if position is valid
      position_originally_valid = (.data[[peptide_col]] == extracted_at_position),
      
      # Try to find the peptide in the protein sequence
      found_start = if_else(
        !is.na(.data[[sequence_col]]),
        as.integer(str_locate(.data[[sequence_col]], fixed(.data[[peptide_col]]))[, 1]),
        NA_integer_
      ),
      
      # Determine position status
      position_status = case_when(
        is.na(.data[[sequence_col]]) ~ "no_protein_sequence",
        position_originally_valid ~ "valid_original",
        !position_originally_valid & !is.na(found_start) ~ "fixed",
        !position_originally_valid & is.na(found_start) ~ "unfixable"
      ),
      
      # Set corrected positions
      start_corrected = case_when(
        position_status == "valid_original" ~ as.integer(.data[[start_col]]),
        position_status == "fixed" ~ found_start,
        TRUE ~ NA_integer_
      ),
      
      end_corrected = case_when(
        position_status %in% c("valid_original", "fixed") ~ 
          start_corrected + nchar(.data[[peptide_col]]) - 1L,
        TRUE ~ NA_integer_
      ),
      
      # Calculate how much the position shifted (for investigation)
      position_shift = if_else(
        position_status == "fixed",
        start_corrected - as.integer(.data[[start_col]]),
        NA_integer_
      )
    ) %>%
    # Clean up: use corrected positions as main positions
    mutate(
      start = start_corrected,
      end = end_corrected
    ) %>%
    # Remove temporary columns (keep tracking columns)
    select(-extracted_at_position, -found_start, -start_corrected, -end_corrected)
}

# ============================================================================
# EXTRACT FLANKING REGIONS
# ============================================================================

extract_flanking_regions <- function(data, 
                                     sequence_col = "sequence",
                                     peptide_col = "peptide",
                                     start_col = "start",
                                     end_col = "end",
                                     n_flank_size = 10,
                                     c_flank_size = 10) {
  #' Extract N-terminal and C-terminal flanking regions around epitopes
  #' 
  #' Extracts amino acid sequences flanking each epitope and pads with X to a
  #' fixed-width context window (n_flank_size + peptide + c_flank_size).
  #' 
  #' Padding is directional: N-flank is left-padded, C-flank is right-padded.
  #' This preserves the Schechter-Berger cleavage-site frame so that position
  #' columns (N10..N1, P1..P9, C1..C10) are always correctly aligned.
  #' 
  #' param data Data frame with epitopes and protein sequences
  #' param n_flank_size Number of residues to extract BEFORE epitope (default: 10)
  #' param c_flank_size Number of residues to extract AFTER epitope (default: 10)
  #' 
  #' return Data frame with added columns:
  #'   - n_flank: N-terminal flank, padded to n_flank_size (X on left)
  #'   - c_flank: C-terminal flank, padded to c_flank_size (X on right)
  #'   - n_flank_raw: real N-terminal flank (no padding)
  #'   - c_flank_raw: real C-terminal flank (no padding)
  #'   - n_flank_len_real: number of real residues in N-flank (0..n_flank_size)
  #'   - c_flank_len_real: number of real residues in C-flank (0..c_flank_size)
  #'   - full_context: n_flank + peptide + c_flank (always n_flank_size + pep_len + c_flank_size)
  #'   - protein_length: real protein length (unpadded)
  
  data %>%
    mutate(
      # Ensure we have protein length
      protein_length = nchar(.data[[sequence_col]]),
      
      # === N-TERMINAL FLANKING REGION ===
      n_flank_actual_start = pmax(1, .data[[start_col]] - n_flank_size),
      n_flank_actual_end = .data[[start_col]] - 1,
      
      n_flank_raw = if_else(
        n_flank_actual_end >= 1,
        substr(.data[[sequence_col]], n_flank_actual_start, n_flank_actual_end),
        ""
      ),
      n_flank_len_real = nchar(n_flank_raw),
      n_flank = paste0(strrep("X", n_flank_size - n_flank_len_real), n_flank_raw),
      
      # === C-TERMINAL FLANKING REGION ===
      c_flank_actual_start = .data[[end_col]] + 1,
      c_flank_actual_end = pmin(protein_length, .data[[end_col]] + c_flank_size),
      
      c_flank_raw = if_else(
        c_flank_actual_start <= protein_length,
        substr(.data[[sequence_col]], c_flank_actual_start, c_flank_actual_end),
        ""
      ),
      c_flank_len_real = nchar(c_flank_raw),
      c_flank = paste0(c_flank_raw, strrep("X", c_flank_size - c_flank_len_real)),
      
      # === COMBINED CONTEXT (always fixed width) ===
      full_context = paste0(n_flank, .data[[peptide_col]], c_flank),
      
      # Distance from termini (useful features)
      distance_from_n_terminus = .data[[start_col]] - 1,
      distance_from_c_terminus = protein_length - .data[[end_col]]
    ) %>%
    # Remove temporary calculation columns
    select(
      -n_flank_actual_start, -n_flank_actual_end, 
      -c_flank_actual_start, -c_flank_actual_end
    )
}
# ============================================================================
# EXTRACT CLEAVAGE SITE POSITIONS
# ============================================================================

extract_cleavage_positions <- function(data,
                                       peptide_col = "peptide",
                                       n_flank_col = "n_flank",
                                       c_flank_col = "c_flank",
                                       flank_size = as.integer(Sys.getenv("FLANK_SIZE", "5"))) {
  #' Extract specific amino acid positions at N-terminal and C-terminal cleavage sites
  #'
  #' Uses Schechter-Berger nomenclature to extract the amino acids at key
  #' positions around each cleavage site.
  #'
  #' NOMENCLATURE:
  #'   ...N10..N4 N3 N2 N1 | P1 P2 P3 P4 P5 P6 P7 P8 P9 | C1 C2 C3 C4..C10...
  #'                       ^cut                         ^cut
  #'
  #'   P1 = residue immediately BEFORE the cut (most important!)
  #'   P1' = residue immediately AFTER the cut
  
  # Helper to build N-position columns (reading right-to-left from the cut)
  make_n_pos <- function(i) {
    rlang::expr(
      if_else(n_flank_len >= !!i,
              substr(.data[[n_flank_col]], n_flank_len - !!(i - 1), n_flank_len - !!(i - 1)),
              NA_character_)
    )
  }
  # Helper to build C-position columns (left-to-right away from the cut)
  make_c_pos <- function(i) {
    rlang::expr(
      if_else(c_flank_len >= !!i,
              substr(.data[[c_flank_col]], !!i, !!i),
              NA_character_)
    )
  }
  if (!flank_size %in% c(5L, 10L)) {
    stop("extract_cleavage_positions: flank_size must be 5 or 10, got ",
         flank_size)
  }
  # N{L}..N1 (left -> right toward the cut) and C1..C{L}
  n_pos_exprs <- rlang::set_names(
    lapply(seq(flank_size, 1), make_n_pos), paste0("N", seq(flank_size, 1)))
  c_pos_exprs <- rlang::set_names(
    lapply(seq_len(flank_size), make_c_pos), paste0("C", seq_len(flank_size)))

  data |>
    mutate(
      # Store lengths for indexing
      pep_len     = nchar(.data[[peptide_col]]),
      n_flank_len = nchar(.data[[n_flank_col]]),
      c_flank_len = nchar(.data[[c_flank_col]])
    ) |>
    # N-flank positions: N{L}..N1 (left -> right toward the cut)
    mutate(!!!n_pos_exprs) |>
    # Peptide positions: P1 through P9
    mutate(
      P1 = substr(.data[[peptide_col]], 1, 1),
      P2 = substr(.data[[peptide_col]], 2, 2),
      P3 = substr(.data[[peptide_col]], 3, 3),
      P4 = substr(.data[[peptide_col]], 4, 4),
      P5 = substr(.data[[peptide_col]], 5, 5),
      P6 = substr(.data[[peptide_col]], 6, 6),
      P7 = substr(.data[[peptide_col]], 7, 7),
      P8 = substr(.data[[peptide_col]], 8, 8),
      P9 = substr(.data[[peptide_col]], 9, 9)
    ) |>
    # C-flank positions: C1..C{L}
    mutate(!!!c_pos_exprs) |>
    # Remove temporary length columns
    select(-pep_len, -n_flank_len, -c_flank_len)
}

# =========================================
# NetSurfP - 3.0 functions
# =========================================
# Build lookup table: UniProt ID → NSP3 csv path
build_nsp3_path_lookup <- function(nsp3_root = "data/processed/nsp3/") {
  
  csv_files <- list.files(
    nsp3_root,
    pattern    = "\\.csv$",
    recursive  = TRUE,
    full.names = TRUE
  )
  
  # Path looks like: .../batch_1/01/4999_Q16678/4999_Q16678.csv
  # basename(dirname(path)) = "4999_Q16678"
  # sub("^[0-9]+_", "", ...) = "Q16678"
  uniprot_from_path <- function(path) {
    folder <- basename(dirname(path))
    sub("^[0-9]+_", "", folder)
  }
  
  tibble(
    path       = csv_files,
    uniprot_id = uniprot_from_path(csv_files)
  )
}

# ─────────────────────────────────────────
# Read a single NSP3 output csv
# Returns clean per-residue tibble
# ─────────────────────────────────────────
read_nsp3_csv <- function(path, uniprot_id) {
  
  df <- data.table::fread(path, header = TRUE) |>
    as_tibble()
  
  names(df) <- trimws(names(df))
  names(df) <- gsub("[", "_", names(df), fixed = TRUE)
  names(df) <- gsub("]", "",  names(df), fixed = TRUE)
  
  df |>
    select(
      n, seq, rsa,
      q8, p_q8_G, p_q8_H, p_q8_I, p_q8_B,
      p_q8_E, p_q8_S, p_q8_T, p_q8_C,
      disorder
    ) |>
    mutate(
      n          = as.integer(n),
      rsa        = as.numeric(rsa),
      disorder   = as.numeric(disorder),
      q8         = as.character(q8),
      across(starts_with("p_q"), as.numeric),
      uniprot    = uniprot_id
    )
}

# ─────────────────────────────────────────
# Aggregate NSP3 features over a window
# of residues (peptide, nflank, cflank etc)
# Now only computes RSA and disorder (Q8 handled by point system)
# ─────────────────────────────────────────
aggregate_nsp3_window <- function(res_df, target_len, pad_side = "none", fallback = NULL) {
  # Impute short/empty flanks, then compute mean.
  # pad_side: "left" (N-flank, repeat first) / "right" (C-flank, repeat last)
  #           / "none" (peptide, always full length).
  # fallback: single-row df (P1 or P9) used when window is completely empty.
  if (nrow(res_df) == 0) {
    if (is.null(fallback)) {
      return(tibble(
        mean_rsa = NA_real_, mean_disorder = NA_real_
      ))
    }
    res_df <- fallback
  }
  impute <- function(v, n, side) {
    if (length(v) >= n) return(v[seq_len(n)])
    pad_val <- if (side == "left") v[1] else v[length(v)]
    pad <- rep(pad_val, n - length(v))
    if (side == "left") c(pad, v) else c(v, pad)
  }
  rsa <- impute(res_df$rsa, target_len, pad_side)
  dis <- impute(res_df$disorder, target_len, pad_side)
  tibble(
    mean_rsa      = mean(rsa, na.rm = TRUE),
    mean_disorder = mean(dis, na.rm = TRUE)
  )
}

# ─────────────────────────────────────────
# Extract NSP3 features for one peptide
# across three windows:
#   peptide / nflank / cflank
# Returns RSA and disorder only (Q8 handled by extract_nsp3_q8_features)
# ─────────────────────────────────────────
extract_nsp3_windows <- function(uniprot_id,
                                 nflank_start, nflank_end,
                                 pep_start,    pep_end,
                                 cflank_start, cflank_end,
                                 nsp3_split,
                                 flank_size = as.integer(Sys.getenv("FLANK_SIZE", "5"))) {
  
  na_row <- tibble(
    mean_rsa_peptide = NA_real_, mean_disorder_peptide = NA_real_,
    mean_rsa_nflank  = NA_real_, mean_disorder_nflank  = NA_real_,
    mean_rsa_cflank  = NA_real_, mean_disorder_cflank  = NA_real_
  )
  
  res <- nsp3_split[[uniprot_id]]
  if (is.null(res)) return(na_row)
  
  # Slice each window by residue number
  pep_rows    <- res[res$n >= pep_start    & res$n <= pep_end, ]
  nflank_rows <- if (!is.na(nflank_start) && !is.na(nflank_end) && nflank_end >= nflank_start) {
    res[res$n >= nflank_start & res$n <= nflank_end, ]
  } else {
    res[0, ]
  }
  cflank_rows <- if (!is.na(cflank_start) && !is.na(cflank_end) && cflank_end >= cflank_start) {
    res[res$n >= cflank_start & res$n <= cflank_end, ]
  } else {
    res[0, ]
  }
  
  # Aggregate each window (impute flanks to FLANK_SIZE; peptide always 9 real)
  pep_feats    <- aggregate_nsp3_window(pep_rows,    target_len = 9, pad_side = "none")
  nflank_feats <- aggregate_nsp3_window(nflank_rows, target_len = flank_size, pad_side = "left",
                                        fallback = if (nrow(pep_rows) > 0) pep_rows[1, ] else NULL)
  cflank_feats <- aggregate_nsp3_window(cflank_rows, target_len = flank_size, pad_side = "right",
                                        fallback = if (nrow(pep_rows) > 0) pep_rows[nrow(pep_rows), ] else NULL)
  
  # Add suffix so columns don't clash
  names(pep_feats)    <- paste0(names(pep_feats),    "_peptide")
  names(nflank_feats) <- paste0(names(nflank_feats), "_nflank")
  names(cflank_feats) <- paste0(names(cflank_feats), "_cflank")
  
  bind_cols(pep_feats, nflank_feats, cflank_feats)
}


# Load netmhcpan batches
#
# Read and combine all NetMHCpan batch CSV files (only 9 mers NOW)
load_netmhcpan_batches <- function(netmhcpan_dir = "data/processed/netmhcpan/",
                                   binders_only = TRUE,
                                   peptide_length = NULL) {
  
  csv_files <- list.files(netmhcpan_dir, pattern = "\\.csv$", full.names = TRUE)
  cat("NetMHCpan batch files found:", length(csv_files), "\n")
  
  real_colnames <- c("Pos", "Peptide", "ID", "core", "icore", "Score", "Rank", "Ave", "NB")
  # Column types are FORCED. The hub1 ctools build (NetMHCpan 4.2f) writes
  # a 3-line csv preamble (#command echo, HLA line, column header with
  # EL_score/EL_rank) vs the old local build's 2 lines (HLA + header) —
  # with skip=2 the 4.2f header row survives as a "data" row and its
  # "EL_rank"/"NB" text tokens would make Rank/NB character columns
  # (readr guesses types per file, BEFORE any filter runs). Forced types
  # turn the junk row into NA rows, which the peptide-length / NB filters
  # then drop; old-format files parse byte-identically. Verified on hub1:
  # 189,120 9-mer binders before/after; 1 junk row per 4.2f file dropped.
  real_coltypes <- cols(
    Pos     = col_integer(),
    Peptide = col_character(),
    ID      = col_character(),
    core    = col_character(),
    icore   = col_character(),
    Score   = col_double(),
    Rank    = col_double(),
    Ave     = col_double(),
    NB      = col_integer()
  )
  
  map(csv_files, function(f) {
    # The 4.2f junk header row (survives skip=2) produces exactly 5
    # EXPECTED parsing problems (text tokens in Pos/Score/Rank/Ave/NB).
    # Suppress the repetitive per-file warnings, but keep a hard guard:
    # more than 5 problems means a genuine format break — fail loudly.
    df <- suppressWarnings(
      read_table(f, skip = 2, col_names = real_colnames, col_types = real_coltypes,
                 show_col_types = FALSE)
    )
    n_problems <- nrow(readr::problems(df))
    if (n_problems > 5) {
      stop("netMHCpan csv format problem in ", f, ": ", n_problems,
           " parsing failures (expected at most 5 junk-header values)")
    }
    if (!is.null(peptide_length)) df <- df |> filter(nchar(Peptide) == peptide_length)
    if (binders_only) df <- df |> filter(NB == 1)
    df
  }, .progress = TRUE) |>
    list_rbind()
}

get_netmhcpan_total <- function(netmhcpan_dir = "data/processed/netmhcpan/",
                                peptide_length = NULL,
                                valid_ids = NULL) {
  csv_files <- list.files(netmhcpan_dir, pattern = "\\.csv$", full.names = TRUE)
  cat("Counting total peptides across", length(csv_files), "NetMHCpan files...\n")
  
  real_colnames <- c("Pos", "Peptide", "ID", "core", "icore", "Score", "Rank", "Ave", "NB")
  # Same forced column types as load_netmhcpan_batches() — see the comment
  # there for why (4.2f 3-line preamble vs legacy 2-line).
  real_coltypes <- cols(
    Pos     = col_integer(),
    Peptide = col_character(),
    ID      = col_character(),
    core    = col_character(),
    icore   = col_character(),
    Score   = col_double(),
    Rank    = col_double(),
    Ave     = col_double(),
    NB      = col_integer()
  )
  
  total_peptides <- map_dbl(csv_files, function(f) {
    # The 4.2f junk header row (survives skip=2) produces exactly 5
    # EXPECTED parsing problems (text tokens in Pos/Score/Rank/Ave/NB).
    # Suppress the repetitive per-file warnings, but keep a hard guard:
    # more than 5 problems means a genuine format break — fail loudly.
    df <- suppressWarnings(
      read_table(f, skip = 2, col_names = real_colnames, col_types = real_coltypes,
                 show_col_types = FALSE)
    )
    n_problems <- nrow(readr::problems(df))
    if (n_problems > 5) {
      stop("netMHCpan csv format problem in ", f, ": ", n_problems,
           " parsing failures (expected at most 5 junk-header values)")
    }
    if (!is.null(peptide_length)) df <- df |> filter(nchar(Peptide) == peptide_length)
    if (!is.null(valid_ids)) {
      df <- df |> 
        mutate(uniprot_id = str_split_i(ID, "_", 2)) |>
        filter(uniprot_id %in% valid_ids)
    }
    nrow(df)
  }, .progress = TRUE) |> sum()
  
  return(total_peptides)
}

### Alpha fold features
# ── AlphaFold pLDDT helpers ───────────────────────────────────────────────────

#' Read one AlphaFold PDB and return a per-residue pLDDT lookup table.
#'
#' AlphaFold stores pLDDT in the B-factor field.
#' We keep only CA atoms so we get exactly one row per residue.
#'
#' @param uniprot_id  Character. UniProt accession (= PDB file stem).
#' @param dir         Character. Directory that holds the .pdb files.
#' @return A tibble with columns: uniprot_id, residue_num, aa, plddt
#'         Returns NULL (with a warning) if the file cannot be read.

extract_plddt_lookup <- function(uniprot_id, dir) {
  #' Extract per-residue pLDDT from an AlphaFold PDB using base R string parsing.
  #'
  #' PDB ATOM record format (columns are 1-indexed):
  #'   13-16  Atom name (e.g. " CA ")
  #'   18     Alternate location indicator
  #'   23-26  Residue sequence number (integer)
  #'   27     Code for insertion of residues
  #'   31-38  Orthogonal coordinates X
  #'   39-46  Orthogonal coordinates Y
  #'   47-54  Orthogonal coordinates Z
  #'   61-66  Occupancy (sometimes) or temperature factor
  #'   61-66  Actually: columns 61-66 = occupancy, 67-76 = segid
  #'
  #' AlphaFold PDBs store pLDDT in the B-factor column (cols 61-66).
  #' We only need CA atoms (one per residue) for pLDDT scores.
  
  pdb_path <- file.path(dir, paste0(uniprot_id, ".pdb"))
  
  tryCatch({
    lines <- readLines(pdb_path, warn = FALSE)
    
    # Filter ATOM records for CA atoms only
    atom_lines <- lines[substr(lines, 1, 6) == "ATOM  " &
                        substr(lines, 13, 16) == " CA "]
    
    if (length(atom_lines) == 0) {
      warning(sprintf("[extract_plddt_lookup] No CA atoms found for %s", uniprot_id))
      return(NULL)
    }
    
    # Extract residue numbers (columns 23-26)
    residue_nums <- as.integer(trimws(substr(atom_lines, 23, 26)))
    
    # Extract B-factor / pLDDT (columns 61-66)
    plddt_scores <- as.numeric(trimws(substr(atom_lines, 61, 66)))
    
    # Extract residue name (columns 18-20, three-letter code)
    residue_names <- trimws(substr(atom_lines, 18, 20))
    
    tibble::tibble(
      uniprot_id  = uniprot_id,
      residue_num = residue_nums,
      aa          = residue_names,
      plddt       = plddt_scores
    )
  }, error = function(e) {
    warning(sprintf("[extract_plddt_lookup] Failed for %s: %s",
                    uniprot_id, e$message))
    NULL
  })
}


#' Build a full pLDDT lookup list from all PDB files in a directory.
#'
#' @param proteins_needed  Character vector of UniProt IDs to load.
#' @param dir              Directory containing .pdb files.
#' @return A named list (keyed by uniprot_id).
#'         Each element is a tibble with residue_num, aa, plddt.

build_plddt_lookup <- function(proteins_needed, dir) {
  # Discover which proteins actually have a PDB file
  af_files        <- list.files(dir, pattern = "\\.pdb$", full.names = FALSE)
  af_uniprot_all  <- stringr::str_remove(af_files, "\\.pdb$")
  af_uniprot_filt <- af_uniprot_all[af_uniprot_all %in% proteins_needed]
  
  n_found   <- length(af_uniprot_filt)
  n_needed  <- length(proteins_needed)
  n_missing <- n_needed - n_found
  
  message(sprintf(
    "AlphaFold PDBs found: %d / %d needed  (%d missing)",
    n_found, n_needed, n_missing
  ))
  
  if (n_missing > 0 & n_missing <= 10) {
    # Only show missing IDs if there are few of them
    missing_ids <- setdiff(proteins_needed, af_uniprot_filt)
    message("Missing UniProt IDs: ",
            paste(missing_ids, collapse = ", "))
  } else if (n_missing > 10) {
    message(sprintf("(%d missing proteins not listed)", n_missing))
  }
  
  # Load all files with progress indication
  message("Loading pLDDT data...")
  lookup_flat <- purrr::map(af_uniprot_filt, extract_plddt_lookup,
                            dir = dir, .progress = TRUE) |>
    purrr::list_rbind()
  
  message(sprintf(
    "Loaded pLDDT for %d proteins, %d residues total.",
    dplyr::n_distinct(lookup_flat$uniprot_id),
    nrow(lookup_flat)
  ))
  
  # Return as a named list (fast access by protein)
  split(lookup_flat, lookup_flat$uniprot_id)
}


#' Extract per-residue pLDDT scores for one genomic window.
#'
#' @param uid          UniProt ID (character).
#' @param start        Integer. First residue of the window.
#' @param end          Integer. Last residue of the window.
#' @param lookup_split Named list produced by build_plddt_lookup().
#' @return A numeric vector of pLDDT scores (one per residue in order).
#'         Returns NA_real_ if the protein is missing or the window is empty.

extract_plddt_vector <- function(uid, start, end, lookup_split) {
  lkp <- lookup_split[[uid]]
  if (is.null(lkp) || nrow(lkp) == 0) return(NA_real_)
  
  vals <- lkp$plddt[lkp$residue_num >= start & lkp$residue_num <= end]
  if (length(vals) == 0) return(NA_real_)
  vals   # full vector, in residue order
}


#' Summarise a pLDDT vector to a scalar mean (safe version).
#' Useful when you just want one number per region.

mean_plddt_region <- function(uid, start, end, lookup_split) {
  v <- extract_plddt_vector(uid, start, end, lookup_split)
  if (all(is.na(v))) return(NA_real_)
  mean(v, na.rm = TRUE)
}


#' Extract pLDDT vector with imputation for short/empty flanks.
#' Empty window → use fallback (P1 or P9 pLDDT). Partially empty → pad
#' with boundary value to target_len.
extract_plddt_imputed <- function(uid, start, end, lookup_split,
                                  target_len, pad_side, fallback) {
  v <- extract_plddt_vector(uid, start, end, lookup_split)
  if (length(v) == 0 || all(is.na(v))) v <- fallback
  if (is.null(v) || length(v) == 0) return(rep(NA_real_, target_len))
  if (length(v) >= target_len) return(v[seq_len(target_len)])
  pad_val <- if (pad_side == "left") v[1] else v[length(v)]
  pad <- rep(pad_val, target_len - length(v))
  if (pad_side == "left") c(pad, v) else c(v, pad)
}

# ============================================================================
# RE-ENGINEERED NETSURFP Q8 FEATURES — BIOLOGICAL POINT SYSTEM
# ============================================================================

# Constants used by compute_q8_full_context and make_na_result
Q8_MIN_RUNS <- c(
  H = 4L, G = 3L, I = 5L, E = 2L,
  B = 1L, T = 2L, S = 1L, C = 1L
)
Q8_STATES <- names(Q8_MIN_RUNS)
RESCUE_THRESHOLD <- 0.4


#' Find contiguous runs in a character vector
#' @return data.frame: value, start, end, len
find_all_runs <- function(x) {
  r <- rle(x)
  ends   <- cumsum(r$lengths)
  starts <- ends - r$lengths + 1L
  data.frame(
    value = r$values,
    start = starts,
    end   = ends,
    len   = r$lengths,
    stringsAsFactors = FALSE
  )
}


#' Determine which window(s) a run overlaps
#' @param run_start Integer start of run (in full-context coords)
#' @param run_end Integer end of run
#' @param nfl_end Last position of nflank in full context
#' @param pep_end Last position of peptide in full context
#' @return Character vector: subset of c("nflank", "peptide", "cflank")
run_overlaps_windows <- function(run_start, run_end, nfl_end, pep_end) {
  windows <- character(0)
  if (run_start <= nfl_end)                      windows <- c(windows, "nflank")
  if (run_end > nfl_end & run_start <= pep_end)  windows <- c(windows, "peptide")
  if (run_end > pep_end)                         windows <- c(windows, "cflank")
  windows
}


#' Extract Q8 probability matrix from NSP3 data for a given window
#'
#' @param nsp3_protein data.frame of NSP3 output for one protein
#' @param start Start position (1-indexed, protein coordinates)
#' @param end End position (1-indexed, protein coordinates)
#' @return Matrix with nrow = (end - start + 1), ncol = 8
extract_q8_matrix <- function(nsp3_protein, start, end) {
  if (is.null(nsp3_protein) || start < 1 || end < start) {
    return(matrix(NA_real_, nrow = 0, ncol = 8,
                  dimnames = list(NULL, Q8_STATES)))
  }
  
  # Filter by residue number (safe — doesn't assume row order)
  rows <- nsp3_protein[nsp3_protein$n >= start & nsp3_protein$n <= end, ]
  
  if (nrow(rows) == 0) {
    return(matrix(NA_real_, nrow = 0, ncol = 8,
                  dimnames = list(NULL, Q8_STATES)))
  }
  
  # These match the column names from read_nsp3_csv
  q8_cols <- c("p_q8_H", "p_q8_G", "p_q8_I", "p_q8_E",
               "p_q8_B", "p_q8_T", "p_q8_S", "p_q8_C")
  mat <- as.matrix(rows[, q8_cols])
  colnames(mat) <- Q8_STATES
  mat
}

#' Impute a Q8 probability block to a fixed number of rows.
#' Pads with the boundary row (left = first, right = last) or fallback.
impute_q8_block <- function(mat, target_rows, pad_side, fallback_row) {
  if (nrow(mat) == 0) {
    return(matrix(rep(fallback_row, target_rows), nrow = target_rows, byrow = TRUE,
                  dimnames = list(NULL, Q8_STATES)))
  }
  if (nrow(mat) >= target_rows) return(mat[seq_len(target_rows), , drop = FALSE])
  pad_row <- if (pad_side == "left") mat[1, ] else mat[nrow(mat), ]
  pad <- matrix(rep(pad_row, target_rows - nrow(mat)),
                nrow = target_rows - nrow(mat), byrow = TRUE)
  if (pad_side == "left") rbind(pad, mat) else rbind(mat, pad)
}


#' Core: compute Q8 points and transitions on a full-context probability matrix
#'
#' @param prob_matrix Matrix [n_residues x 8], colnames = Q8_STATES.
#'   Rows ordered: nflank residues, then peptide, then cflank
#' @param n_nflank Integer length of nflank (can be 0 if at protein start)
#' @param n_peptide Integer length of peptide (9)
#' @param n_cflank Integer length of cflank (can be 0 if at protein end)
#' @param rescue_threshold Numeric (default 0.4)
#' @return Single-row tibble with point and transition features
compute_q8_full_context <- function(prob_matrix,
                                    n_nflank,
                                    n_peptide,
                                    n_cflank,
                                    rescue_threshold = RESCUE_THRESHOLD) {
  
  n_total <- nrow(prob_matrix)
  
  if (n_total == 0 || is.null(prob_matrix)) {
    return(make_na_result())
  }
  
  stopifnot(all(Q8_STATES %in% colnames(prob_matrix)))
  prob_matrix <- prob_matrix[, Q8_STATES, drop = FALSE]
  
  # Window boundaries in full-context coordinates (1-indexed)
  nfl_end <- n_nflank
  pep_end <- n_nflank + n_peptide
  
  # --- Step 1: Argmax assignment ---
  argmax_idx <- apply(prob_matrix, 1, which.max)
  primary    <- Q8_STATES[argmax_idx]
  
  # --- Step 2: Find all runs from argmax ---
  all_runs <- find_all_runs(primary)
  
  # --- Step 3: Identify qualifying runs (meet minimum) ---
  qualifying <- all_runs |>
    mutate(min_needed = Q8_MIN_RUNS[value]) |>
    filter(len >= min_needed)
  
  # --- Step 4: Rescue for runs that are exactly 1 short ---
  shortfall <- all_runs |>
    mutate(min_needed = Q8_MIN_RUNS[value]) |>
    filter(len == min_needed - 1L, min_needed > 1L)
  
  already_qualified <- unique(qualifying$value)
  
  rescue_list <- list()
  
  for (i in seq_len(nrow(shortfall))) {
    state     <- shortfall$value[i]
    run_start <- shortfall$start[i]
    run_end   <- shortfall$end[i]
    
    if (state %in% already_qualified) next
    
    # Check left neighbor
    left_pos <- run_start - 1L
    if (left_pos >= 1 && prob_matrix[left_pos, state] >= rescue_threshold) {
      rescue_list[[length(rescue_list) + 1]] <- data.frame(
        state         = state,
        position      = left_pos,
        prob          = prob_matrix[left_pos, state],
        min_run       = Q8_MIN_RUNS[state],
        new_run_start = left_pos,
        new_run_end   = run_end,
        stringsAsFactors = FALSE
      )
    }
    
    # Check right neighbor
    right_pos <- run_end + 1L
    if (right_pos <= n_total && prob_matrix[right_pos, state] >= rescue_threshold) {
      rescue_list[[length(rescue_list) + 1]] <- data.frame(
        state         = state,
        position      = right_pos,
        prob          = prob_matrix[right_pos, state],
        min_run       = Q8_MIN_RUNS[state],
        new_run_start = run_start,
        new_run_end   = right_pos,
        stringsAsFactors = FALSE
      )
    }
  }
  
  # Resolve rescue conflicts
  rescued_states    <- character(0)
  claimed_positions <- integer(0)
  rescued_runs <- data.frame(
    value = character(0), start = integer(0), end = integer(0),
    stringsAsFactors = FALSE
  )
  
  if (length(rescue_list) > 0) {
    rc_df <- bind_rows(rescue_list) |>
      arrange(desc(min_run), desc(prob))
    
    for (i in seq_len(nrow(rc_df))) {
      s   <- rc_df$state[i]
      pos <- rc_df$position[i]
      
      if (pos %in% claimed_positions) next
      if (s %in% rescued_states) next
      if (s %in% already_qualified) next
      
      claimed_positions <- c(claimed_positions, pos)
      rescued_states    <- c(rescued_states, s)
      rescued_runs <- bind_rows(rescued_runs, data.frame(
        value = s,
        start = rc_df$new_run_start[i],
        end   = rc_df$new_run_end[i],
        stringsAsFactors = FALSE
      ))
    }
  }
  
  # --- Step 5: Combine qualifying + rescued runs ---
  all_valid_runs <- bind_rows(
    qualifying |> select(value, start, end),
    rescued_runs
  )
  
  # --- Step 6: Assign points per window + detect transitions ---
  points <- list(
    nflank  = setNames(rep(0L, 8), Q8_STATES),
    peptide = setNames(rep(0L, 8), Q8_STATES),
    cflank  = setNames(rep(0L, 8), Q8_STATES)
  )
  
  trans_n_pep <- setNames(rep(0L, 8), Q8_STATES)
  trans_pep_c <- setNames(rep(0L, 8), Q8_STATES)
  
  for (i in seq_len(nrow(all_valid_runs))) {
    state <- all_valid_runs$value[i]
    rs    <- all_valid_runs$start[i]
    re    <- all_valid_runs$end[i]
    
    windows <- run_overlaps_windows(rs, re, nfl_end, pep_end)
    
    for (w in windows) {
      points[[w]][state] <- 1L
    }
    
    if ("nflank" %in% windows && "peptide" %in% windows) {
      trans_n_pep[state] <- 1L
    }
    if ("peptide" %in% windows && "cflank" %in% windows) {
      trans_pep_c[state] <- 1L
    }
  }
  
  # --- Step 7: Assemble output ---
  result <- c(
    setNames(points$peptide, paste0("q8point_", Q8_STATES, "_peptide")),
    setNames(points$nflank,  paste0("q8point_", Q8_STATES, "_nflank")),
    setNames(points$cflank,  paste0("q8point_", Q8_STATES, "_cflank")),
    setNames(trans_n_pep,    paste0("q8trans_", Q8_STATES, "_n_pep")),
    setNames(trans_pep_c,    paste0("q8trans_", Q8_STATES, "_pep_c"))
  )
  
  as_tibble_row(result)
}


#' Helper: NA result for missing data
make_na_result <- function() {
  nms <- c(
    paste0("q8point_", Q8_STATES, "_peptide"),
    paste0("q8point_", Q8_STATES, "_nflank"),
    paste0("q8point_", Q8_STATES, "_cflank"),
    paste0("q8trans_", Q8_STATES, "_n_pep"),
    paste0("q8trans_", Q8_STATES, "_pep_c")
  )
  as_tibble_row(setNames(rep(NA_integer_, length(nms)), nms))
}


#' Full extraction for one peptide: builds full context, computes Q8 points
#'
#' @param uniprot_id UniProt ID
#' @param nflank_start Start of N-flank (protein coordinates, 1-indexed)
#' @param nflank_end End of N-flank
#' @param pep_start Start of peptide
#' @param pep_end End of peptide
#' @param cflank_start Start of C-flank
#' @param cflank_end End of C-flank
#' @param nsp3_split Named list of NSP3 data.frames by protein
#' @return Single-row tibble with q8point and q8trans features
extract_nsp3_q8_features <- function(uniprot_id,
                                     nflank_start, nflank_end,
                                     pep_start, pep_end,
                                     cflank_start, cflank_end,
                                     nsp3_split,
                                     flank_size = as.integer(Sys.getenv("FLANK_SIZE", "5"))) {
  
  nsp3_prot <- nsp3_split[[uniprot_id]]
  if (is.null(nsp3_prot)) return(make_na_result())
  
  if (is.na(pep_start) || is.na(pep_end)) return(make_na_result())
  
  pep_mat <- extract_q8_matrix(nsp3_prot, pep_start, pep_end)
  if (nrow(pep_mat) == 0) return(make_na_result())
  
  nflank_block <- impute_q8_block(
    extract_q8_matrix(nsp3_prot, nflank_start, nflank_end),
    target_rows = flank_size, pad_side = "left",
    fallback_row = pep_mat[1, ])
  cflank_block <- impute_q8_block(
    extract_q8_matrix(nsp3_prot, cflank_start, cflank_end),
    target_rows = flank_size, pad_side = "right",
    fallback_row = pep_mat[nrow(pep_mat), ])
  
  mat_full <- rbind(nflank_block, pep_mat, cflank_block)
  compute_q8_full_context(mat_full, n_nflank = flank_size, n_peptide = nrow(pep_mat),
                          n_cflank = flank_size)
}

#  Cliff's Delta (overflow-safe, chunked computation) 
cliff_delta_sampled <- function(x, y, n_sample = 50000, seed = 42) {
  set.seed(seed)
  if (length(x) > n_sample) x <- sample(x, n_sample)
  if (length(y) > n_sample) y <- sample(y, n_sample)
  
  x_chunks <- split(x, ceiling(seq_along(x) / 1000)) # small chunks: outer() makes chunk*length(y) doubles; 5000*50k = 2 GB -> OOM risk
  total_greater <- 0; total_less <- 0; total_pairs <- 0
  
  for (chunk in x_chunks) {
    comparisons <- outer(chunk, y, FUN = function(a, b) sign(a - b))
    total_greater <- total_greater + sum(comparisons > 0)
    total_less    <- total_less    + sum(comparisons < 0)
    total_pairs   <- total_pairs   + length(comparisons)
  }
  
  delta <- (total_greater - total_less) / total_pairs
  magnitude <- case_when(
    abs(delta) < 0.147 ~ "negligible",
    abs(delta) < 0.33  ~ "small",
    abs(delta) < 0.474 ~ "medium",
    TRUE               ~ "large"
  )
  list(estimate = delta, magnitude = magnitude)
}

sample_bin_matched <- function(df_pos, df_neg, n_bins, seed = 42) {
  breaks <- seq(0, 2, length.out = n_bins + 1)
  
  pos_binned <- df_pos |>
    mutate(rank_bin = cut(rank, breaks = breaks, include.lowest = TRUE))
  neg_binned <- df_neg |>
    mutate(rank_bin = cut(rank, breaks = breaks, include.lowest = TRUE))
  
  props <- pos_binned |> 
    count(rank_bin, name = "n_pos") |> 
    mutate(prop = n_pos / sum(n_pos))
  avail <- neg_binned |> 
    count(rank_bin, name = "n_available")
  
  plan <- props |>
    left_join(avail, by = "rank_bin") |>
    mutate(n_available = replace_na(n_available, 0),
           max_total = ifelse(prop > 0, n_available / prop, Inf))
  
  max_n <- floor(min(plan$max_total))
  plan <- plan |> mutate(n_sample = floor(max_n * prop))
  
  set.seed(seed)
  plan |>
    select(rank_bin, n_sample) |>
    pmap_dfr(function(rank_bin, n_sample) {
      neg_binned |>
        filter(rank_bin == !!rank_bin) |>
        slice_sample(n = n_sample) # random within each bin
    }) |>
    mutate(label = 0)
}

# =============================================================================
# Amino Acid Encoding Functions
# =============================================================================

#' Amino acid order shared by all encoding matrices
AA_ORDER <- c(
  "A", "C", "D", "E", "F", "G", "H", "I", "K", "L",
  "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y", "X"
)

#' BLOSUM50 substitution matrix
#' Each amino acid is represented by its 20-dimensional BLOSUM50 row vector.
#' Source: NCBI, same encoding used by NetMHCpan 4.0–4.2
#' NAs are encoded as all-zero vectors.
BLOSUM50 <- matrix(c(
  # A   C   D   E   F   G   H   I   K   L   M   N   P   Q   R   S   T   V   W   Y   X
  5, -1, -2, -1, -3,  0, -2, -1, -1, -2, -1, -1, -1, -1, -2,  1,  0,  0, -3, -2, -1, # A
  -1, 13, -4, -3, -2, -3, -3, -2, -3, -2, -2, -2, -4, -3, -4, -1, -1, -1, -5, -3, -1, # C
  -2, -4,  8,  2, -5, -1, -1, -4, -1, -4, -4,  2, -1,  0, -2,  0, -1, -4, -5, -3, -1, # D
  -1, -3,  2,  6, -3, -3,  0, -4,  1, -3, -2,  0, -1,  2,  0, -1, -1, -3, -3, -2, -1, # E
  -3, -2, -5, -3,  8, -4, -1,  0, -4,  1,  0, -4, -4, -4, -3, -3, -2, -1,  1,  4, -1, # F
  0, -3, -1, -3, -4,  8, -2, -4, -2, -4, -3,  0, -2, -2, -3,  0, -2, -4, -3, -3, -1, # G
  -2, -3, -1,  0, -1, -2, 10, -4,  0, -3, -1,  1, -2,  1,  0, -1, -2, -4, -3,  2, -1, # H
  -1, -2, -4, -4,  0, -4, -4,  5, -3,  2,  2, -3, -3, -3, -4, -3, -1,  4, -3, -1, -1, # I
  -1, -3, -1,  1, -4, -2,  0, -3,  6, -3, -2,  0, -1,  2,  3,  0, -1, -3, -3, -2, -1, # K
  -2, -2, -4, -3,  1, -4, -3,  2, -3,  5,  3, -4, -4, -2, -3, -3, -1,  1, -2, -1, -1, # L
  -1, -2, -4, -2,  0, -3, -1,  2, -2,  3,  7, -2, -3,  0, -2, -2, -1,  1, -1,  0, -1, # M
  -1, -2,  2,  0, -4,  0,  1, -3,  0, -4, -2,  7, -2,  0, -1,  1,  0, -3, -4, -2, -1, # N
  -1, -4, -1, -1, -4, -2, -2, -3, -1, -4, -3, -2, 10, -1, -3, -1, -1, -3, -4, -3, -1, # P
  -1, -3,  0,  2, -4, -2,  1, -3,  2, -2,  0,  0, -1,  7,  1,  0, -1, -3, -1, -1, -1, # Q
  -2, -4, -2,  0, -3, -3,  0, -4,  3, -3, -2, -1, -3,  1,  7, -1, -1, -3, -3, -1, -1, # R
  1, -1,  0, -1, -3,  0, -1, -3,  0, -3, -2,  1, -1,  0, -1,  5,  2, -2, -4, -2, -1, # S
  0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1,  0, -1, -1, -1,  2,  5,  0, -3, -2, -1, # T
  0, -1, -4, -3, -1, -4, -4,  4, -3,  1,  1, -3, -3, -3, -3, -2,  0,  5, -3, -1, -1, # V
  -3, -5, -5, -3,  1, -3, -3, -3, -3, -2, -1, -4, -4, -1, -3, -4, -3, -3, 15,  2, -1, # W
  -2, -3, -3, -2,  4, -3,  2, -1, -2, -1,  0, -2, -3, -1, -1, -2, -2, -1,  2,  8, -1, # Y
  -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1  # X
), nrow = 21, ncol = 21, byrow = TRUE,
dimnames = list(
  c("A","C","D","E","F","G","H","I","K","L","M","N","P","Q","R","S","T","V","W","Y","X"),
  c("A","C","D","E","F","G","H","I","K","L","M","N","P","Q","R","S","T","V","W","Y","X")
))

#' BLOSUM62 substitution matrix
#' Source: NCBI official BLOSUM62 (https://ftp.ncbi.nih.gov/blast/matrices/BLOSUM62),
#' subset to our 21-AA alphabet. NCBI X row/col values preserved.
BLOSUM62 <- matrix(c(
  # A   C   D   E   F   G   H   I   K   L   M   N   P   Q   R   S   T   V   W   Y   X
  4,  0, -2, -1, -2,  0, -2, -1, -1, -1, -1, -2, -1, -1, -1,  1,  0,  0, -3, -2,  0, # A
  0,  9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2, -2, # C
 -2, -3,  6,  2, -3, -1, -1, -3, -1, -4, -3,  1, -1,  0, -2,  0, -1, -3, -4, -3, -1, # D
 -1, -4,  2,  5, -3, -2,  0, -3,  1, -3, -2,  0, -1,  2,  0,  0, -1, -2, -3, -2, -1, # E
 -2, -2, -3, -3,  6, -3, -1,  0, -3,  0,  0, -3, -4, -3, -3, -2, -2, -1,  1,  3, -1, # F
  0, -3, -1, -2, -3,  6, -2, -4, -2, -4, -3,  0, -2, -2, -2,  0, -2, -3, -2, -3, -1, # G
 -2, -3, -1,  0, -1, -2,  8, -3, -1, -3, -2,  1, -2,  0,  0, -1, -2, -3, -2,  2, -1, # H
 -1, -1, -3, -3,  0, -4, -3,  4, -3,  2,  1, -3, -3, -3, -3, -2, -1,  3, -3, -1, -1, # I
 -1, -3, -1,  1, -3, -2, -1, -3,  5, -2, -1,  0, -1,  1,  2,  0, -1, -2, -3, -2, -1, # K
 -1, -1, -4, -3,  0, -4, -3,  2, -2,  4,  2, -3, -3, -2, -2, -2, -1,  1, -2, -1, -1, # L
 -1, -1, -3, -2,  0, -3, -2,  1, -1,  2,  5, -2, -2,  0, -1, -1, -1,  1, -1, -1, -1, # M
 -2, -3,  1,  0, -3,  0,  1, -3,  0, -3, -2,  6, -2,  0,  0,  1,  0, -3, -4, -2, -1, # N
 -1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2,  7, -1, -2, -1, -1, -2, -4, -3, -2, # P
 -1, -3,  0,  2, -3, -2,  0, -3,  1, -2,  0,  0, -1,  5,  1,  0, -1, -2, -2, -1, -1, # Q
 -1, -3, -2,  0, -3, -2,  0, -3,  2, -2, -1,  0, -2,  1,  5, -1, -1, -3, -3, -2, -1, # R
  1, -1,  0,  0, -2,  0, -1, -2,  0, -2, -1,  1, -1,  0, -1,  4,  1, -2, -3, -2,  0, # S
  0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1,  0, -1, -1, -1,  1,  5,  0, -2, -2,  0, # T
  0, -1, -3, -2, -1, -3, -3,  3, -2,  1,  1, -3, -2, -2, -3, -2,  0,  4, -3, -1, -1, # V
 -3, -2, -4, -3,  1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11,  2, -2, # W
 -2, -2, -3, -2,  3, -3,  2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1,  2,  7, -1, # Y
  0, -2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -2, -1, -1,  0,  0, -1, -2, -1, -1  # X
), nrow = 21, ncol = 21, byrow = TRUE, dimnames = list(AA_ORDER, AA_ORDER))

#' BLOSUM80 substitution matrix
#' Source: NCBI official BLOSUM80 (https://ftp.ncbi.nih.gov/blast/matrices/BLOSUM80),
#' subset to our 21-AA alphabet. NCBI X row/col values preserved.
BLOSUM80 <- matrix(c(
  # A   C   D   E   F   G   H   I   K   L   M   N   P   Q   R   S   T   V   W   Y   X
  7, -1, -3, -2, -4,  0, -3, -3, -1, -3, -2, -3, -1, -2, -3,  2,  0, -1, -5, -4, -1, # A
 -1, 13, -7, -7, -4, -6, -7, -2, -6, -3, -3, -5, -6, -5, -6, -2, -2, -2, -5, -5, -4, # C
 -3, -7, 10,  2, -6, -3, -2, -7, -2, -7, -6,  2, -3, -1, -3, -1, -2, -6, -8, -6, -3, # D
 -2, -7,  2,  8, -6, -4,  0, -6,  1, -6, -4, -1, -2,  3, -1, -1, -2, -4, -6, -5, -2, # E
 -4, -4, -6, -6, 10, -6, -2, -1, -5,  0,  0, -6, -6, -5, -5, -4, -4, -2,  0,  4, -3, # F
  0, -6, -3, -4, -6,  9, -4, -7, -3, -7, -5, -1, -5, -4, -4, -1, -3, -6, -6, -6, -3, # G
 -3, -7, -2,  0, -2, -4, 12, -6, -1, -5, -4,  1, -4,  1,  0, -2, -3, -5, -4,  3, -2, # H
 -3, -2, -7, -6, -1, -7, -6,  7, -5,  2,  2, -6, -5, -5, -5, -4, -2,  4, -5, -3, -2, # I
 -1, -6, -2,  1, -5, -3, -1, -5,  8, -4, -3,  0, -2,  2,  3, -1, -1, -4, -6, -4, -2, # K
 -3, -3, -7, -6,  0, -7, -5,  2, -4,  6,  3, -6, -5, -4, -4, -4, -3,  1, -4, -2, -2, # L
 -2, -3, -6, -4,  0, -5, -4,  2, -3,  3,  9, -4, -4, -1, -3, -3, -1,  1, -3, -3, -2, # M
 -3, -5,  2, -1, -6, -1,  1, -6,  0, -6, -4,  9, -4,  0, -1,  1,  0, -5, -7, -4, -2, # N
 -1, -6, -3, -2, -6, -5, -4, -5, -2, -5, -4, -4, 12, -3, -3, -2, -3, -4, -7, -6, -3, # P
 -2, -5, -1,  3, -5, -4,  1, -5,  2, -4, -1,  0, -3,  9,  1, -1, -1, -4, -4, -3, -2, # Q
 -3, -6, -3, -1, -5, -4,  0, -5,  3, -4, -3, -1, -3,  1,  9, -2, -2, -4, -5, -4, -2, # R
  2, -2, -1, -1, -4, -1, -2, -4, -1, -4, -3,  1, -2, -1, -2,  7,  2, -3, -6, -3, -1, # S
  0, -2, -2, -2, -4, -3, -3, -2, -1, -3, -1,  0, -3, -1, -2,  2,  8,  0, -5, -3, -1, # T
 -1, -2, -6, -4, -2, -6, -5,  4, -4,  1,  1, -5, -4, -4, -4, -3,  0,  7, -5, -3, -2, # V
 -5, -5, -8, -6,  0, -6, -4, -5, -6, -4, -3, -7, -7, -4, -5, -6, -5, -5, 16,  3, -5, # W
 -4, -5, -6, -5,  4, -6,  3, -3, -4, -2, -3, -4, -6, -3, -4, -3, -3, -3,  3, 11, -3, # Y
 -1, -4, -3, -2, -3, -3, -2, -2, -2, -2, -2, -2, -3, -2, -2, -1, -1, -2, -5, -3, -2  # X
), nrow = 21, ncol = 21, byrow = TRUE, dimnames = list(AA_ORDER, AA_ORDER))

#' BLOSUM45 substitution matrix
#' Source: NCBI official BLOSUM45 (https://ftp.ncbi.nih.gov/blast/matrices/BLOSUM45),
#' subset to our 21-AA alphabet. NCBI X row/col values preserved.
BLOSUM45 <- matrix(c(
  #  A  C  D  E  F  G  H  I  K  L  M  N  P  Q  R  S  T  V  W  Y  X
   5, -1, -2, -1, -2,  0, -2, -1, -1, -1, -1, -1, -1, -1, -2,  1,  0,  0, -2, -2,  0, # A
  -1, 12, -3, -3, -2, -3, -3, -3, -3, -2, -2, -2, -4, -3, -3, -1, -1, -1, -5, -3, -2, # C
  -2, -3,  7,  2, -4, -1,  0, -4,  0, -3, -3,  2, -1,  0, -1,  0, -1, -3, -4, -2, -1, # D
  -1, -3,  2,  6, -3, -2,  0, -3,  1, -2, -2,  0,  0,  2,  0,  0, -1, -3, -3, -2, -1, # E
  -2, -2, -4, -3,  8, -3, -2,  0, -3,  1,  0, -2, -3, -4, -2, -2, -1,  0,  1,  3, -1, # F
   0, -3, -1, -2, -3,  7, -2, -4, -2, -3, -2,  0, -2, -2, -2,  0, -2, -3, -2, -3, -1, # G
  -2, -3,  0,  0, -2, -2, 10, -3, -1, -2,  0,  1, -2,  1,  0, -1, -2, -3, -3,  2, -1, # H
  -1, -3, -4, -3,  0, -4, -3,  5, -3,  2,  2, -2, -2, -2, -3, -2, -1,  3, -2,  0, -1, # I
  -1, -3,  0,  1, -3, -2, -1, -3,  5, -3, -1,  0, -1,  1,  3, -1, -1, -2, -2, -1, -1, # K
  -1, -2, -3, -2,  1, -3, -2,  2, -3,  5,  2, -3, -3, -2, -2, -3, -1,  1, -2,  0, -1, # L
  -1, -2, -3, -2,  0, -2,  0,  2, -1,  2,  6, -2, -2,  0, -1, -2, -1,  1, -2,  0, -1, # M
  -1, -2,  2,  0, -2,  0,  1, -2,  0, -3, -2,  6, -2,  0,  0,  1,  0, -3, -4, -2, -1, # N
  -1, -4, -1,  0, -3, -2, -2, -2, -1, -3, -2, -2,  9, -1, -2, -1, -1, -3, -3, -3, -1, # P
  -1, -3,  0,  2, -4, -2,  1, -2,  1, -2,  0,  0, -1,  6,  1,  0, -1, -3, -2, -1, -1, # Q
  -2, -3, -1,  0, -2, -2,  0, -3,  3, -2, -1,  0, -2,  1,  7, -1, -1, -2, -2, -1, -1, # R
   1, -1,  0,  0, -2,  0, -1, -2, -1, -3, -2,  1, -1,  0, -1,  4,  2, -1, -4, -2,  0, # S
   0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1,  0, -1, -1, -1,  2,  5,  0, -3, -1,  0, # T
   0, -1, -3, -3,  0, -3, -3,  3, -2,  1,  1, -3, -3, -3, -2, -1,  0,  5, -3, -1, -1, # V
  -2, -5, -4, -3,  1, -2, -3, -2, -2, -2, -2, -4, -3, -2, -2, -4, -3, -3, 15,  3, -2, # W
  -2, -3, -2, -2,  3, -3,  2,  0, -1,  0,  0, -2, -3, -1, -1, -2, -1, -1,  3,  8, -1, # Y
   0, -2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0, -1, -2, -1, -1  # X
), nrow = 21, ncol = 21, byrow = TRUE, dimnames = list(AA_ORDER, AA_ORDER))

#' BLOSUM90 substitution matrix
#' Source: NCBI official BLOSUM90 (https://ftp.ncbi.nih.gov/blast/matrices/BLOSUM90,
#' 1/2-bit units — hence smaller magnitudes than BLOSUM80),
#' subset to our 21-AA alphabet. NCBI X row/col values preserved.
BLOSUM90 <- matrix(c(
  #  A  C  D  E  F  G  H  I  K  L  M  N  P  Q  R  S  T  V  W  Y  X
   5, -1, -3, -1, -3,  0, -2, -2, -1, -2, -2, -2, -1, -1, -2,  1,  0, -1, -4, -3, -1, # A
  -1,  9, -5, -6, -3, -4, -5, -2, -4, -2, -2, -4, -4, -4, -5, -2, -2, -2, -4, -4, -3, # C
  -3, -5,  7,  1, -5, -2, -2, -5, -1, -5, -4,  1, -3, -1, -3, -1, -2, -5, -6, -4, -2, # D
  -1, -6,  1,  6, -5, -3, -1, -4,  0, -4, -3, -1, -2,  2, -1, -1, -1, -3, -5, -4, -2, # E
  -3, -3, -5, -5,  7, -5, -2, -1, -4,  0, -1, -4, -4, -4, -4, -3, -3, -2,  0,  3, -2, # F
   0, -4, -2, -3, -5,  6, -3, -5, -2, -5, -4, -1, -3, -3, -3, -1, -3, -5, -4, -5, -2, # G
  -2, -5, -2, -1, -2, -3,  8, -4, -1, -4, -3,  0, -3,  1,  0, -2, -2, -4, -3,  1, -2, # H
  -2, -2, -5, -4, -1, -5, -4,  5, -4,  1,  1, -4, -4, -4, -4, -3, -1,  3, -4, -2, -2, # I
  -1, -4, -1,  0, -4, -2, -1, -4,  6, -3, -2,  0, -2,  1,  2, -1, -1, -3, -5, -3, -1, # K
  -2, -2, -5, -4,  0, -5, -4,  1, -3,  5,  2, -4, -4, -3, -3, -3, -2,  0, -3, -2, -2, # L
  -2, -2, -4, -3, -1, -4, -3,  1, -2,  2,  7, -3, -3,  0, -2, -2, -1,  0, -2, -2, -1, # M
  -2, -4,  1, -1, -4, -1,  0, -4,  0, -4, -3,  7, -3,  0, -1,  0,  0, -4, -5, -3, -2, # N
  -1, -4, -3, -2, -4, -3, -3, -4, -2, -4, -3, -3,  8, -2, -3, -2, -2, -3, -5, -4, -2, # P
  -1, -4, -1,  2, -4, -3,  1, -4,  1, -3,  0,  0, -2,  7,  1, -1, -1, -3, -3, -3, -1, # Q
  -2, -5, -3, -1, -4, -3,  0, -4,  2, -3, -2, -1, -3,  1,  6, -1, -2, -3, -4, -3, -2, # R
   1, -2, -1, -1, -3, -1, -2, -3, -1, -3, -2,  0, -2, -1, -1,  5,  1, -2, -4, -3, -1, # S
   0, -2, -2, -1, -3, -3, -2, -1, -1, -2, -1,  0, -2, -1, -2,  1,  6, -1, -4, -2, -1, # T
  -1, -2, -5, -3, -2, -5, -4,  3, -3,  0,  0, -4, -3, -3, -3, -2, -1,  5, -3, -3, -2, # V
  -4, -4, -6, -5,  0, -4, -3, -4, -5, -3, -2, -5, -5, -3, -4, -4, -4, -3, 11,  2, -3, # W
  -3, -4, -4, -4,  3, -5,  1, -2, -3, -2, -2, -3, -4, -3, -3, -3, -2, -3,  2,  8, -2, # Y
  -1, -3, -2, -2, -2, -2, -2, -2, -1, -2, -1, -2, -2, -1, -2, -1, -1, -2, -3, -2, -2  # X
), nrow = 21, ncol = 21, byrow = TRUE, dimnames = list(AA_ORDER, AA_ORDER))

#' Kidera–Gō factor matrix (10 factors per amino acid)
#' Source: github.com/vadimnazarov/kidera-atchley (kidera.txt),
#' Kidera et al. 10-factor scores as reproduced in the Scheraga JBSD paper.
#' X has no published factors → zeros (matches NA-as-zero convention).
KIDERA <- matrix(c(
  # A
  -1.56, -1.67, -0.97, -0.27, -0.93, -0.78, -0.2,  -0.08,  0.21, -0.48,
  # C
   0.12, -0.89,  0.45, -1.05, -0.71,  2.41,  1.52, -0.69,  1.13,  1.10,
  # D
   0.58, -0.22, -1.58,  0.81, -0.92,  0.15, -1.52,  0.47,  0.76,  0.70,
  # E
  -1.45,  0.19, -1.61,  1.17, -1.31,  0.40,  0.04,  0.38, -0.35, -0.12,
  # F
  -0.21,  0.98, -0.36, -1.43,  0.22, -0.81,  0.67,  1.10,  1.71, -0.44,
  # G
   1.46, -1.96, -0.23, -0.16,  0.10, -0.11,  1.32,  2.36, -1.66,  0.46,
  # H
  -0.41,  0.52, -0.28,  0.28,  1.61,  1.01, -1.85,  0.47,  1.13,  1.63,
  # I
  -0.73, -0.16,  1.79, -0.77, -0.54,  0.03, -0.83,  0.51,  0.66, -1.78,
  # K
  -0.34,  0.82, -0.23,  1.70,  1.54, -1.62,  1.15, -0.08, -0.48,  0.60,
  # L
  -1.04,  0.00, -0.24, -1.10, -0.55, -2.05,  0.96, -0.76,  0.45,  0.93,
  # M
  -1.40,  0.18, -0.42, -0.73,  2.00,  1.52,  0.26,  0.11, -1.27,  0.27,
  # N
   1.14, -0.07, -0.12,  0.81,  0.18,  0.37, -0.09,  1.23,  1.10, -1.73,
  # P
   2.06, -0.33, -1.15, -0.75,  0.88, -0.45,  0.30, -2.30,  0.74, -0.28,
  # Q
  -0.47,  0.24,  0.07,  1.10,  1.10,  0.59,  0.84, -0.71, -0.03, -2.33,
  # R
   0.22,  1.27,  1.37,  1.87, -1.70,  0.46,  0.92, -0.39,  0.23,  0.93,
  # S
   0.81, -1.08,  0.16,  0.42, -0.21, -0.43, -1.89, -1.15, -0.97, -0.23,
  # T
   0.26, -0.70,  1.21,  0.63, -0.10,  0.21,  0.24, -1.15, -0.56,  0.19,
  # V
  -0.74, -0.71,  2.04, -0.40,  0.50, -0.81, -1.07,  0.06, -0.46,  0.65,
  # W
   0.30,  2.10, -0.72, -1.57, -1.16,  0.57, -0.48, -0.40, -2.30, -0.60,
  # Y
   1.38,  1.48,  0.80, -0.56,  0.00, -0.68, -0.31,  1.03, -0.05,  0.53,
  # X
   0.00,  0.00,  0.00,  0.00,  0.00,  0.00,  0.00,  0.00,  0.00,  0.00
), nrow = 21, ncol = 10, byrow = TRUE,
dimnames = list(AA_ORDER, paste0("KF", 1:10)))

#' Atchley factor matrix (5 factors per amino acid)
#' Source: github.com/vadimnazarov/kidera-atchley (atchley.txt),
#' Atchley et al. 2005 PNAS 102(18):6395 five factors P1..P5.
#' X has no published factors → zeros.
ATCHLEY <- matrix(c(
  # A
  -0.591, -1.302, -0.733,  1.570, -0.146,
  # C
  -1.343,  0.465, -0.862, -1.020, -0.255,
  # D
   1.050,  0.302, -3.656, -0.259, -3.242,
  # E
   1.357, -1.453,  1.477,  0.113, -0.837,
  # F
  -1.006, -0.590,  1.891, -0.397,  0.412,
  # G
  -0.384,  1.652,  1.330,  1.045,  2.064,
  # H
   0.336, -0.417, -1.673, -1.474, -0.078,
  # I
  -1.239, -0.547,  2.131,  0.393,  0.816,
  # K
   1.831, -0.561,  0.533, -0.277,  1.648,
  # L
  -1.019, -0.987, -1.505,  1.266, -0.912,
  # M
  -0.663, -1.524,  2.219, -1.005,  1.212,
  # N
   0.945,  0.828,  1.299, -0.169,  0.933,
  # P
   0.189,  2.081, -1.628,  0.421, -1.392,
  # Q
   0.931, -0.179, -3.005, -0.503, -1.853,
  # R
   1.538, -0.055,  1.502,  0.440,  2.897,
  # S
  -0.228,  1.399, -4.760,  0.670, -2.647,
  # T
  -0.032,  0.326,  2.213,  0.908,  1.313,
  # V
  -1.337, -0.279, -0.544,  1.242, -1.262,
  # W
  -0.595,  0.009,  0.672, -2.128, -0.184,
  # Y
   0.260,  0.830,  3.097, -0.838,  1.512,
  # X
   0.000,  0.000,  0.000,  0.000,  0.000
), nrow = 21, ncol = 5, byrow = TRUE,
dimnames = list(AA_ORDER, paste0("AF", 1:5)))

# Load-time validation: all matrices share the AA order; BLOSUMs are symmetric.
for (.mat_name in c("BLOSUM45", "BLOSUM50", "BLOSUM62", "BLOSUM80", "BLOSUM90",
                    "KIDERA", "ATCHLEY")) {
  .m <- get(.mat_name)
  stopifnot(
    identical(rownames(.m), AA_ORDER),
    nrow(.m) == 21
  )
  if (startsWith(.mat_name, "BLOSUM")) {
    stopifnot(isSymmetric(unname(.m)))
  }
}
rm(.mat_name, .m)

#' Sparse (one-hot) encode a single position column
#'
#' @param df        A data frame
#' @param pos_col   Name of the position column (character)
#' @param alphabet  Character vector of valid amino acid levels
#' @return A tibble with one binary column per level, named {pos_col}_{aa}.
#'         NAs and unexpected characters become all-zero rows.
sparse_encode_position <- function(df, pos_col, alphabet = c(
  "A","C","D","E","F","G","H","I","K","L","M","N","P","Q","R","S","T","V","W","Y","X"
)) {
  values <- df[[pos_col]]
  
  unexpected <- setdiff(na.omit(unique(values)), alphabet)
  if (length(unexpected) > 0) {
    warning(
      "Position '", pos_col, "' contains unexpected values: ",
      paste(unexpected, collapse = ", "),
      " — these will be treated as NA (all zeros)."
    )
    values[values %in% unexpected] <- NA
  }
  
  map_dfc(alphabet, \(aa) {
    tibble(!!paste0(pos_col, "_", aa) := as.integer(!is.na(values) & values == aa))
  })
}

#' Matrix-encode a single position column
#'
#' @param df      A data frame
#' @param pos_col Name of the position column (character)
#' @param mat     Encoding matrix: rows = amino acids (rownames), cols = features
#'                (colnames). Works for square AA-to-AA matrices (BLOSUMs, colnames
#'                = AAs) and factor matrices (Kidera/Atchley, colnames = KFn/AFn).
#' @return A tibble with one column per matrix column, named {pos_col}_{colname}.
#'         NAs and unexpected characters become all-zero rows.
matrix_encode_position <- function(df, pos_col, mat) {
  values <- df[[pos_col]]
  aa_names <- rownames(mat)
  
  unexpected <- setdiff(na.omit(unique(values)), aa_names)
  if (length(unexpected) > 0) {
    warning(
      "Position '", pos_col, "' contains unexpected values: ",
      paste(unexpected, collapse = ", "),
      " — these will be treated as NA (all zeros)."
    )
    values[values %in% unexpected] <- NA
  }
  
  # Build index: map each value to a row in the encoding matrix
  idx <- match(values, aa_names)
  
  # Extract rows; NAs get a zero vector
  encoded <- matrix(0, nrow = length(values), ncol = ncol(mat))
  valid <- !is.na(idx)
  encoded[valid, ] <- mat[idx[valid], ]
  
  colnames(encoded) <- paste0(pos_col, "_", colnames(mat))
  as_tibble(encoded)
}

# ── Allele switch (paths + labels only, no logic change) ───────────────────
# Each allele run reads ONLY its own FASTA (separated files, no union).
# 0201 helpers return the legacy flat strings byte-identical; every other
# tag derives its paths from the tag itself (hla_a0301 -> HLA-A03:01,
# data/processed/hla_a0301/, data/raw/fasta/hla_a0301_positives_only.fasta).
ALLELE_TAGS <- c("hla0201", "hla_a0101", "hla_a0207",
                 "hla_a0202", "hla_a0203", "hla_a0204", "hla_a0205",
                 "hla_a0206", "hla_a0211",
                 "hla_a0301", "hla_a2402", "hla_a2902", "hla_a3001",
                 "hla_b0702", "hla_b0801", "hla_b1501", "hla_b2705",
                 "hla_b4402", "hla_b5701")

parse_allele_arg <- function() {
  # Runners (run_pipeline.R) set ALLELE_TAG for sourced steps; direct
  # Rscript <script> [allele] keeps working (CLI -> env unset -> default).
  env <- Sys.getenv("ALLELE_TAG")
  if (nzchar(env)) return(match.arg(env, ALLELE_TAGS))
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) == 0) "hla0201" else match.arg(args[1], ALLELE_TAGS)
}

PROCESSED_PREFIX_FOR <- function(allele) {
  if (allele == "hla0201") "data/processed/" else paste0("data/processed/", allele, "/")
}

pp <- function(f, allele) paste0(PROCESSED_PREFIX_FOR(allele), f)

FIGURE_DIR_FOR <- function(allele) {
  if (allele == "hla0201") "results/figures/netmhcpan/" else paste0("results/figures/netmhcpan_", allele, "/")
}

HLA_FOR <- function(allele) {
  # netMHCpan allele string: hla_a0301 -> HLA-A03:01
  if (allele == "hla0201") return("HLA-A02:01")
  t <- sub("^hla_", "", allele)
  sprintf("HLA-%s%s:%s", toupper(substr(t, 1, 1)), substr(t, 2, 3), substr(t, 4, 5))
}

HLA_PLOT_FOR <- function(allele) {
  if (allele == "hla0201") return("HLA-A*02:01")
  t <- sub("^hla_", "", allele)
  sprintf("HLA-%s*%s:%s", toupper(substr(t, 1, 1)), substr(t, 2, 3), substr(t, 4, 5))
}

FASTA_FOR <- function(allele) {
  if (allele == "hla0201") "data/raw/fasta/combined_positives_only.fasta" else paste0("data/raw/fasta/", allele, "_positives_only.fasta")
}

NETMHCPAN_DIR_FOR <- function(allele) {
  if (allele == "hla0201") "data/processed/netmhcpan/" else paste0("data/processed/", allele, "/netmhcpan/")
}

POS_ALL_FOR <- function(allele) {
  if (allele == "hla0201") "data/processed/pos_EL_all_epitopes_hla0201.csv" else pp(paste0("pos_EL_all_epitopes_", allele, ".csv"), allele)
}

POS9_FOR <- function(allele) {
  if (allele == "hla0201") "data/processed/pos_EL_9mers_epitopes_hla0201.csv" else pp(paste0("pos_EL_9mers_epitopes_", allele, ".csv"), allele)
}

STAGES_FOR <- function(allele) {
  if (allele == "hla0201") "data/processed/iedb_stage_counts.csv" else pp("iedb_stage_counts.csv", allele)
}

cat("functions.R loaded successfully.\n")
