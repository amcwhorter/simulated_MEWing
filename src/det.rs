//! Hash maps and sets with a fixed hash function. The standard library seeds
//! its hasher randomly on every run, which changes iteration order and so
//! would make two runs with the same --seed differ.
pub type HashMap<K, V> = std::collections::HashMap<K, V, rustc_hash::FxBuildHasher>;
pub type HashSet<T> = std::collections::HashSet<T, rustc_hash::FxBuildHasher>;
