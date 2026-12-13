//! ISLA v2 Stage 1 laboratory runner: `verify`, `stage1` (T1..T4a), `probes` (D1..D3), or `all`.

mod probes;
mod stage1;
mod verify;

fn main() {
    let cmd = std::env::args().nth(1).unwrap_or_else(|| "all".to_string());
    let ok = match cmd.as_str() {
        "verify" => verify::run_verify(),
        "stage1" => stage1::run_stage1(),
        "probes" => {
            probes::run_probes();
            true
        }
        "all" => {
            let v = verify::run_verify();
            let s = stage1::run_stage1();
            probes::run_probes();
            v && s
        }
        other => {
            eprintln!("Usage: isla-lab [verify|stage1|probes|all] (got `{other}`)");
            std::process::exit(2);
        }
    };
    if !ok {
        std::process::exit(1);
    }
}
