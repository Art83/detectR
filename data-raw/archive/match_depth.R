#' Which reference context is closest to your own run
#'
#' Compares the proteins detected in your run with what each reference
#' context saw, so a miss can be judged against a reference of similar depth.
#' Nothing is asked about the workflow. The list of detections carries the
#' depth.
#'
#' @param detected Character vector of gene symbols or UniProt accessions
#'   detected in your run, as for [expect()]. Give every protein you
#'   detected, not only those of interest.
#' @param matrix Optional filter on the reference matrix: `"plasma"`,
#'   `"csf"`, `"tissue"` or `"whole body"`.
#'
#' @return A data frame with one row per reference and context, sorted with
#'   the closest first: `label` (reference:context, usable as `context` in
#'   [expect()]), `matrix`, `n_reference` (proteins the context saw with
#'   unique evidence), `n_shared` (of those, detected in your run),
#'   `share_of_reference` (`n_shared / n_reference`), `share_of_yours`
#'   (`n_shared / n_detected`) and `jaccard`, the ranking score.
#'   `n_detected` counts your proteins that match a reviewed protein.
#'
#' @details A context counts a protein as seen when its call is `routine` or
#'   `near_limit`. The closest context is the one with the highest Jaccard
#'   overlap, which is high only when the two lists are of similar size and
#'   share most of their members. A run much deeper or shallower than every
#'   reference gets a low Jaccard everywhere, and the table shows that. Use
#'   `share_of_yours` to check that your run and the reference sample the same
#'   matrix: a low value means many of your proteins were never seen there.
#'
#' @examples
#' seen <- subset(detect_context, reference == "beimers2025" &
#'   context == "plasma_magnet" & call == "routine")$uniprot
#' head(match_depth(seen, matrix = "plasma"), 3)
#' @export
match_depth <- function(detected, matrix = NULL) {
  r <- .resolve(detected)
  mine <- unique(stats::na.omit(r$uniprot))
  if (!length(mine)) stop("No query matches a reviewed human protein.", call. = FALSE)
  ctx <- .tab("detect_context")
  if (!is.null(matrix)) {
    bad <- setdiff(matrix, ctx$matrix)
    if (length(bad)) {
      stop("Unknown matrix: ", paste(bad, collapse = ", "), ". Use one of ",
           paste(unique(ctx$matrix), collapse = ", "), ".", call. = FALSE)
    }
    ctx <- ctx[ctx$matrix %in% matrix, ]
  }
  seen <- ctx[ctx$call %in% c("routine", "near_limit"), c("uniprot", "reference", "context", "matrix")]
  seen$label <- paste(seen$reference, seen$context, sep = ":")
  seen$mine <- seen$uniprot %in% mine
  n_ref <- tapply(seen$uniprot, seen$label, length)
  n_sh <- tapply(seen$mine, seen$label, sum)
  labs <- names(n_ref)
  out <- data.frame(
    label = labs,
    matrix = seen$matrix[match(labs, seen$label)],
    n_reference = as.integer(n_ref),
    n_shared = as.integer(n_sh[labs]),
    stringsAsFactors = FALSE
  )
  out$n_detected <- length(mine)
  out$share_of_reference <- round(out$n_shared / out$n_reference, 3)
  out$share_of_yours <- round(out$n_shared / out$n_detected, 3)
  out$jaccard <- round(out$n_shared / (out$n_reference + out$n_detected - out$n_shared), 3)
  out <- out[order(-out$jaccard), ]
  rownames(out) <- NULL
  out
}
