//! ISLA v2 laboratory runner: `verify`, `stage1` (T1..T4a), `probes` (D1..D3), `stage2` (T4b/T5/D4), or `all`.

mod probes;
mod stage1;
mod stage2;
mod verify;

fn main() {
    let cmd = std::env::args().nth(1).unwrap_or_else(|| "all".to_string());
    let ok = match cmd.as_str() {
        "verify" => verify::run_verify(),
        "stage1" => stage1::run_stage1(),
        "stage2" => stage2::run_stage2(),
        "probes" => {
            probes::run_probes();
            true
        }
        "all" => {
            let v = verify::run_verify();
            let s1 = stage1::run_stage1();
            probes::run_probes();
            let s2 = stage2::run_stage2();
            v && s1 && s2
        }
        other => {
            eprintln!("Usage: isla-lab [verify|stage1|probes|stage2|all] (got `{other}`)");
            std::process::exit(2);
        }
    };
    if !ok {
        std::process::exit(1);
    }
}
