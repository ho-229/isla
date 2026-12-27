//! ISLA v2 Dynamics (Stage 13.0–14.0) laboratory runner: `verify`, `stage13_0`..`stage13_10`, `stage14_0`, or `all`.

mod dynamics;
mod verify;

fn main() {
    let cmd = std::env::args().nth(1).unwrap_or_else(|| "all".to_string());
    let ok = match cmd.as_str() {
        "verify" => verify::run_verify(),
        "stage13_0" => dynamics::s13_0::run_stage13_0(),
        "stage13_1" => dynamics::s13_1::run_stage13_1(),
        "stage13_2" => dynamics::s13_2::run_stage13_2(),
        "stage13_4" => dynamics::s13_4::run_stage13_4(),
        "stage13_5" => dynamics::s13_5::run_stage13_5(),
        "stage13_6" => dynamics::s13_6::run_stage13_6(),
        "stage13_7" => dynamics::s13_7::run_stage13_7(),
        "stage13_8" => dynamics::s13_8::run_stage13_8(),
        "stage13_9" => dynamics::s13_9::run_stage13_9(),
        "stage13_10" => dynamics::s13_10::run_stage13_10(),
        "stage14_0" => dynamics::s14_0::run_stage14_0(),
        "all" => {
            let v = verify::run_verify();
            let s130 = dynamics::s13_0::run_stage13_0();
            let s131 = dynamics::s13_1::run_stage13_1();
            let s132 = dynamics::s13_2::run_stage13_2();
            let s134 = dynamics::s13_4::run_stage13_4();
            let s135 = dynamics::s13_5::run_stage13_5();
            let s136 = dynamics::s13_6::run_stage13_6();
            let s137 = dynamics::s13_7::run_stage13_7();
            let s138 = dynamics::s13_8::run_stage13_8();
            let s139 = dynamics::s13_9::run_stage13_9();
            let s1310 = dynamics::s13_10::run_stage13_10();
            let s140 = dynamics::s14_0::run_stage14_0();
            v && s130
                && s131
                && s132
                && s134
                && s135
                && s136
                && s137
                && s138
                && s139
                && s1310
                && s140
        }
        other => {
            eprintln!(
                "Usage: isla-lab [verify|stage13_0|stage13_1|stage13_2|stage13_4|stage13_5|stage13_6|stage13_7|stage13_8|stage13_9|stage13_10|stage14_0|all] (got `{other}`)"
            );
            std::process::exit(2);
        }
    };
    if !ok {
        std::process::exit(1);
    }
}
