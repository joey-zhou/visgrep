//! Optional native Rust bitwise Hamming MaxSim kernel for `visgrep`.

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

#[inline(always)]
fn hamming_generic(a: &[u8], b: &[u8]) -> u32 {
    let mut dist = 0u32;
    let mut i = 0usize;
    let len = a.len();
    while i + 8 <= len {
        let av = u64::from_ne_bytes([
            a[i],
            a[i + 1],
            a[i + 2],
            a[i + 3],
            a[i + 4],
            a[i + 5],
            a[i + 6],
            a[i + 7],
        ]);
        let bv = u64::from_ne_bytes([
            b[i],
            b[i + 1],
            b[i + 2],
            b[i + 3],
            b[i + 4],
            b[i + 5],
            b[i + 6],
            b[i + 7],
        ]);
        dist += (av ^ bv).count_ones();
        i += 8;
    }
    while i < len {
        dist += (a[i] ^ b[i]).count_ones();
        i += 1;
    }
    dist
}

fn score_all_pages(
    q_slice: &[u8],
    num_queries: usize,
    p_slice: &[u8],
    total_patches: usize,
    row_bytes: usize,
    starts: &[i64],
) -> Vec<f32> {
    let num_pages = starts.len();
    if num_pages == 0 || num_queries == 0 || total_patches == 0 {
        return vec![0.0; num_pages];
    }

    let dim = (row_bytes * 8) as i64;
    let base_score = (num_queries as i64) * dim;

    if row_bytes == 16 {
        let q_pairs: Vec<(u64, u64)> = (0..num_queries)
            .map(|qi| {
                let row = &q_slice[qi * 16..(qi + 1) * 16];
                let q0 = u64::from_ne_bytes(row[0..8].try_into().unwrap());
                let q1 = u64::from_ne_bytes(row[8..16].try_into().unwrap());
                (q0, q1)
            })
            .collect();

        return (0..num_pages)
            .into_par_iter()
            .map(|page_idx| {
                let s0 = starts[page_idx] as usize;
                let s1 = if page_idx + 1 < num_pages {
                    starts[page_idx + 1] as usize
                } else {
                    total_patches
                };
                if s1 <= s0 {
                    return 0.0;
                }
                let mut sum_min_hd = 0i64;
                for &(q0, q1) in &q_pairs {
                    let mut min_hd = u32::MAX;
                    for p_idx in s0..s1 {
                        let off = p_idx * 16;
                        let p0 = u64::from_ne_bytes(p_slice[off..off + 8].try_into().unwrap());
                        let p1 = u64::from_ne_bytes(p_slice[off + 8..off + 16].try_into().unwrap());
                        let hd = (q0 ^ p0).count_ones() + (q1 ^ p1).count_ones();
                        if hd < min_hd {
                            min_hd = hd;
                            if min_hd == 0 {
                                break;
                            }
                        }
                    }
                    sum_min_hd += min_hd as i64;
                }
                (base_score - 2 * sum_min_hd) as f32
            })
            .collect();
    }

    (0..num_pages)
        .into_par_iter()
        .map(|page_idx| {
            let s0 = starts[page_idx] as usize;
            let s1 = if page_idx + 1 < num_pages {
                starts[page_idx + 1] as usize
            } else {
                total_patches
            };
            if s1 <= s0 {
                return 0.0;
            }
            let mut sum_min_hd = 0i64;
            for qi in 0..num_queries {
                let q_row = &q_slice[qi * row_bytes..(qi + 1) * row_bytes];
                let mut min_hd = u32::MAX;
                for p_idx in s0..s1 {
                    let p_row = &p_slice[p_idx * row_bytes..(p_idx + 1) * row_bytes];
                    let hd = hamming_generic(q_row, p_row);
                    if hd < min_hd {
                        min_hd = hd;
                        if min_hd == 0 {
                            break;
                        }
                    }
                }
                sum_min_hd += min_hd as i64;
            }
            (base_score - 2 * sum_min_hd) as f32
        })
        .collect()
}

/// Compute exact bitwise Hamming MaxSim scores for all pages in parallel using Rayon.
#[pyfunction]
fn hamming_maxsim_batch<'py>(
    py: Python<'py>,
    q_packed: PyReadonlyArray2<'py, u8>,
    p_packed: PyReadonlyArray2<'py, u8>,
    page_starts: PyReadonlyArray1<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let q_shape = q_packed.shape();
    let p_shape = p_packed.shape();
    if q_shape[1] != p_shape[1] {
        return Err(PyValueError::new_err(format!(
            "Query width ({}) does not match index width ({})",
            q_shape[1], p_shape[1]
        )));
    }

    let q_slice = q_packed.as_slice().map_err(|_| {
        PyValueError::new_err("q_packed must be C-contiguous uint8 array")
    })?;
    let p_slice = p_packed.as_slice().map_err(|_| {
        PyValueError::new_err("p_packed must be C-contiguous uint8 array")
    })?;
    let starts = page_starts.as_slice().map_err(|_| {
        PyValueError::new_err("page_starts must be C-contiguous int64 array")
    })?;

    let num_queries = q_shape[0];
    let total_patches = p_shape[0];
    let row_bytes = q_shape[1];

    // Release GIL during multi-threaded Rayon scan over packed binary pages.
    let scores = py.allow_threads(|| {
        score_all_pages(q_slice, num_queries, p_slice, total_patches, row_bytes, starts)
    });
    Ok(PyArray1::from_vec(py, scores))
}

#[pymodule]
fn visgrep_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(hamming_maxsim_batch, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_maxsim_128bit_and_24bit() {
        let q = vec![0xFFu8; 16];
        let mut p = vec![0x00u8; 32];
        p[16..32].fill(0xFFu8); // Patch 1 matches q identically (hd=0 => sim=128).
        let scores = score_all_pages(&q, 1, &p, 2, 16, &[0]);
        assert_eq!(scores, vec![128.0]);

        let q24 = vec![0xF0u8, 0x0F, 0xAA];
        let p24 = vec![0x0Fu8, 0xF0, 0x55, 0xF0, 0x0F, 0xAA];
        let s24 = score_all_pages(&q24, 1, &p24, 2, 3, &[0]);
        assert_eq!(s24, vec![24.0]);
    }
}
