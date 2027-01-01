use std::env;
use std::ffi::OsStr;
use std::path::Path;
use std::process;

use tatbot_cli::{COMPILED_DIGEST, COMPILED_FLAVOR, compiled_identity};

fn main() {
    if let Some(repo) = env::var_os("TATBOT_CLI_VERIFY_REPO").filter(|s| !s.is_empty()) {
        match tatbot_cli::cli_identity::compute(Path::new(&repo)) {
            Ok(id) if id.flavor == COMPILED_FLAVOR && id.digest == COMPILED_DIGEST => {
                println!("{}", compiled_identity());
                return;
            }
            _ => process::exit(1),
        }
    }
    if env::var_os("TATBOT_CLI_PRINT_IDENTITY").as_deref() == Some(OsStr::new("1")) {
        println!("{COMPILED_FLAVOR} {COMPILED_DIGEST}");
        return;
    }
    if env::var_os("TATBOT_CLI_PRINT_FLAVOR").as_deref() == Some(OsStr::new("1")) {
        println!("{COMPILED_FLAVOR}");
        return;
    }
    let args: Vec<String> = env::args().skip(1).collect();
    process::exit(tatbot_cli::run(&args));
}
