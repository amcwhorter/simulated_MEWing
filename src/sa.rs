pub enum Schedule {
    Geometric,
    Linear,
    Cosine,
}

pub fn scheduled_beta(i: usize, n_iters: usize, beta_start: f64, beta_end: f64, schedule: &Schedule) -> f64 {
    let t = i as f64 / n_iters as f64;
    match schedule {
        Schedule::Geometric => beta_start * libm::pow(beta_end / beta_start, t),
        Schedule::Linear => beta_start + (beta_end - beta_start) * t,
        Schedule::Cosine => beta_start + (beta_end - beta_start) * (1.0 - libm::cos(std::f64::consts::PI * t)) / 2.0,
    }
}
