//! ISLA v2 Dynamics laboratory runner: `verify`, `stage12_2`, `stage12_3`, `stage12_4`, `stage12_5`, `stage12_6`, `stage12_7`, `stage12_8`, or `all`.

mod dynamics;
mod verify;

fn main() {
    let cmd = std::env::args().nth(1).unwrap_or_else(|| "all".to_string());
    let ok = match cmd.as_str() {
        "verify" => verify::run_verify(),
        "stage12_2" => dynamics::s12_2::run_stage12_2(),
        "stage12_3" => dynamics::s12_3::run_stage12_3(),
        "stage12_4" => dynamics::s12_4::run_stage12_4(),
        "stage12_5" => dynamics::s12_5::run_stage12_5(),
        "stage12_6" => dynamics::s12_6::run_stage12_6(),
        "stage12_7" => dynamics::s12_7::run_stage12_7(),
        "stage12_8" => dynamics::s12_8::run_stage12_8(),
        "all" => {
            let v = verify::run_verify();
            let s122 = dynamics::s12_2::run_stage12_2();
            let s123 = dynamics::s12_3::run_stage12_3();
            let s124 = dynamics::s12_4::run_stage12_4();
            let s125 = dynamics::s12_5::run_stage12_5();
            let s126 = dynamics::s12_6::run_stage12_6();
            let s127 = dynamics::s12_7::run_stage12_7();
            let s128 = dynamics::s12_8::run_stage12_8();
            v && s122 && s123 && s124 && s125 && s126 && s127 && s128
        }
        other => {
            eprintln!(
                "Usage: isla-lab [verify|stage12_2|stage12_3|stage12_4|stage12_5|stage12_6|stage12_7|stage12_8|all] (got `{other}`)"
            );
            std::process::exit(2);
        }
    };
    if !ok {
        std::process::exit(1);
    }
}
