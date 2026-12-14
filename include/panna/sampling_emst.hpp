#pragma once

//! The seed tree of `pair_forest_emst`: a spanning tree built around a uniform
//! random sample of the points, plus a few outliers.
//!
//! `clustering_emst` (`panna/emst_common.hpp`) builds the same kind of tree
//! around the centers of a farthest-first k-center clustering. There the choice
//! of a center depends on the distances from all the previous ones, which
//! forces one full pass over the data per center: on large, high-dimensional
//! data the run time is that of streaming the dataset from memory `sqrt( n )`
//! times. A random sample is known up front, so the points can be assigned to
//! the centers block by block, with both blocks in cache -- and, where the data
//! layout allows it, with a matrix product.
//!
//! This is a separate header because it needs Eigen (through `gemm_tile.hpp`),
//! which the users of `emst_common.hpp` do not all link.

#include "panna/gemm_tile.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "panna/emst_common.hpp"
#include "panna/rand.hpp"
#include "panna/timer.hpp"

namespace panna {

    //! At most how many centers `sampling_emst` adds to the random sample, by
    //! default, by picking the point farthest from all the centers so far.
    //!
    //! A random sample misses the outliers, and these give the tree its longest
    //! edges: it takes only a few such steps to shorten them, at the price of one
    //! pass over the data each. Measured with `pair_forest_emst` on
    //! glove-100-angular and nq-qwen3-4b: without these steps, or with a random
    //! sample smaller than `sqrt( n )`, the search is as fast for `epsilon = 1`
    //! but evaluates 10% to 25% more distances on glove for `epsilon = 0.2`.
    static constexpr size_t SAMPLING_EMST_MAX_FARTHEST_STEPS = 128;

    //! Size of the random sample `sampling_emst` uses by default on `n >= 2` points.
    static size_t sampling_emst_num_centers( size_t n ) {
        const size_t k =
            static_cast<size_t>( std::ceil( std::sqrt( static_cast<double>( n ) ) ) );
        return std::min( n, std::max<size_t>( 2, k ) );
    }

    //! Number of farthest-first steps `sampling_emst` takes by default after
    //! sampling `num_centers` points.
    //!
    //! The steps are kept few compared to the sample, which only matters on small
    //! data. With 128 steps on a few hundred points the tree is almost the exact
    //! one, and its heaviest edge is far shorter than the mutual reachability
    //! distances between the same points when there are many neighbors. Since
    //! `pair_forest_emst_mutual_reachability` fits the hash family to that edge,
    //! it would run out of repetitions before confirming its tree.
    static size_t sampling_emst_num_farthest_steps( size_t num_centers ) {
        return std::min( SAMPLING_EMST_MAX_FARTHEST_STEPS, num_centers / 8 );
    }

    //! Assigns each point of `data` to its closest center.
    //!
    //! `centers` holds the points `center_indices` of `data`. On return
    //! `assignment[i]` is the position in `centers` of a center closest to
    //! point `i`, and `distances[i]` is `Distance::compute` between the two.
    //!
    //! When `GemmTileKernel` is enabled the closest center is found with a
    //! matrix product, whose rounding may pick a center marginally farther than
    //! the closest one. The distance is recomputed exactly for the center that
    //! was picked, so that it is always a valid edge weight.
    template <typename Distance, typename Dataset>
    static void assign_to_centers( const Dataset& data,
                                   const Dataset& centers,
                                   std::vector<uint32_t>& assignment,
                                   std::vector<float>& distances ) {
        constexpr float inf = std::numeric_limits<float>::infinity();
        const size_t n = data.size();
        const size_t k = centers.size();
        assignment.assign( n, 0 );
        distances.assign( n, inf );

        if constexpr ( GemmTileKernel<Dataset, Distance>::enabled ) {
            using Matrix =
                Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
            constexpr size_t POINTS_BLOCK = 256;
            const size_t d = data.get_dimensions();

            /// Everything is translated by the mean of the centers, which
            /// leaves the distances unchanged and limits the cancellation in
            /// `|a|^2 + |b|^2 - 2 a.b` on data far from the origin.
            Matrix c = Eigen::Map<const Matrix>( centers[0].vector, k, d );
            const Eigen::RowVectorXf mean = c.colwise().mean();
            c.rowwise() -= mean;
            const Eigen::VectorXf norms = c.rowwise().squaredNorm();

#pragma omp parallel
            {
                Matrix points;
                Matrix dots;
#pragma omp for schedule( dynamic, 4 )
                for ( size_t begin = 0; begin < n; begin += POINTS_BLOCK ) {
                    const size_t width = std::min( POINTS_BLOCK, n - begin );
                    points = Eigen::Map<const Matrix>( data[begin].vector, width, d ).rowwise() -
                             mean;
                    dots.noalias() = points * c.transpose();
                    for ( size_t i = 0; i < width; i++ ) {
                        /// `|a|^2` is the same for all centers: leave it out.
                        /// A NaN never compares smaller, so it is never picked.
                        const float* row = dots.data() + i * k;
                        float best = inf;
                        uint32_t best_center = 0;
                        for ( size_t j = 0; j < k; j++ ) {
                            const float score = norms[j] - 2.0f * row[j];
                            if ( score < best ) {
                                best = score;
                                best_center = static_cast<uint32_t>( j );
                            }
                        }
                        const float distance =
                            Distance::compute( data[begin + i], centers[best_center] );
                        assignment[begin + i] = best_center;
                        distances[begin + i] = std::isnan( distance ) ? inf : distance;
                    }
                }
            }
        } else {
            constexpr size_t BLOCK = 32;
#pragma omp parallel for schedule( dynamic, 4 )
            for ( size_t begin = 0; begin < n; begin += BLOCK ) {
                const size_t end = std::min( n, begin + BLOCK );
                for ( size_t c_begin = 0; c_begin < k; c_begin += BLOCK ) {
                    const size_t c_end = std::min( k, c_begin + BLOCK );
                    for ( size_t i = begin; i < end; i++ ) {
                        for ( size_t j = c_begin; j < c_end; j++ ) {
                            const float distance = Distance::compute( data[i], centers[j] );
                            if ( distance < distances[i] ) {
                                distances[i] = distance;
                                assignment[i] = static_cast<uint32_t>( j );
                            }
                        }
                    }
                }
            }
        }
    }

    //! Adds up to `steps` centers to a clustering, each time the point farthest
    //! from its center, and moves to it the points that are closer to it than to
    //! their previous center.
    //!
    //! `center_indices`, `assignment` and `distances` are as in
    //! `tree_from_centers`, and are updated in place. The distance of the centers
    //! is set to zero, even where `Distance` does not give zero between a point
    //! and itself, so that no point is picked twice. Stops early when no point is
    //! at a positive distance from its center.
    template <typename Distance, typename Dataset>
    static void add_farthest_centers( const Dataset& data,
                                      size_t steps,
                                      std::vector<size_t>& center_indices,
                                      std::vector<uint32_t>& assignment,
                                      std::vector<float>& distances ) {
        const size_t n = data.size();
        for ( size_t j = 0; j < center_indices.size(); j++ ) {
            assignment[center_indices[j]] = static_cast<uint32_t>( j );
            distances[center_indices[j]] = 0.0f;
        }
        for ( size_t step = 0; step < steps; step++ ) {
            const size_t farthest =
                std::max_element( distances.begin(), distances.end() ) - distances.begin();
            if ( !( distances[farthest] > 0.0f ) ) {
                break;
            }
            const uint32_t center = static_cast<uint32_t>( center_indices.size() );
            center_indices.push_back( farthest );
#pragma omp parallel for schedule( static )
            for ( size_t i = 0; i < n; i++ ) {
                const float distance = Distance::compute( data[i], data[farthest] );
                if ( distance < distances[i] ) {
                    distances[i] = distance;
                    assignment[i] = center;
                }
            }
            assignment[farthest] = center;
            distances[farthest] = 0.0f;
        }
    }

    //! The points of `data` at positions `indices`, in that order.
    template <typename Dataset>
    static Dataset select_points( const Dataset& data, const std::vector<size_t>& indices ) {
        Dataset selected( data.get_dimensions() );
        std::vector<float> buffer( data.get_dimensions() );
        for ( const size_t i : indices ) {
            data[i].into_vec( buffer );
            selected.push_back( buffer.begin(), buffer.end() );
        }
        return selected;
    }

    //! Builds a spanning tree of `data` as follows. First `num_centers` distinct
    //! points are sampled uniformly at random, with the global RNG, and up to
    //! `farthest_steps` more are added with `add_farthest_centers`. Then the tree
    //! is made of the exact EMST of these centers, and of the edge between each
    //! other point and its closest center.
    //!
    //! The edges are sorted in ascending order. Takes
    //! `O( n * ( num_centers + farthest_steps ) )` distance computations.
    template <typename Dataset, typename Distance>
    std::vector<Edge>
    sampling_emst( const Dataset& data, size_t num_centers, size_t farthest_steps ) {
        Timer _t( "sampling_emst" );
        const size_t n = data.size();
        if ( num_centers < 2 || num_centers > n ) {
            throw std::invalid_argument( "sampling_emst: needs between 2 and n centers" );
        }

        std::vector<size_t> center_indices = sample_k( n, num_centers );
        /// `sample_k` returns them in the iteration order of a hash set.
        std::sort( center_indices.begin(), center_indices.end() );

        std::vector<uint32_t> assignment;
        std::vector<float> distances;
        assign_to_centers<Distance>(
            data, select_points( data, center_indices ), assignment, distances );
        add_farthest_centers<Distance>(
            data, farthest_steps, center_indices, assignment, distances );
        return tree_from_centers<Dataset, Distance>(
            select_points( data, center_indices ), center_indices, assignment, distances );
    }

    template <typename Dataset, typename Distance>
    std::vector<Edge> sampling_emst( const Dataset& data ) {
        const size_t num_centers = sampling_emst_num_centers( data.size() );
        return sampling_emst<Dataset, Distance>(
            data, num_centers, sampling_emst_num_farthest_steps( num_centers ) );
    }

} // namespace panna
