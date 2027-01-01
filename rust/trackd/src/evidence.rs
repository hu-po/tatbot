//! Bounded service evidence: current file plus a fixed number of rotated files.
use anyhow::{Result, ensure};
use std::{fs::File, io::Write, path::PathBuf};

pub struct RollingEvidence {
    path: PathBuf,
    file: File,
    bytes: u64,
    limit: u64,
    files: usize,
}

impl RollingEvidence {
    pub fn new(path: PathBuf, limit: u64, files: usize) -> Result<Self> {
        ensure!(
            limit >= 1024 && (1..=32).contains(&files),
            "invalid evidence bounds"
        );
        let file = File::create_new(&path)?;
        Ok(Self {
            path,
            file,
            bytes: 0,
            limit,
            files,
        })
    }

    fn archive_path(&self, index: usize) -> PathBuf {
        let mut path = self.path.as_os_str().to_owned();
        path.push(format!(".{index}"));
        PathBuf::from(path)
    }

    fn rotate(&mut self) -> Result<()> {
        self.file.sync_all()?;
        if self.files == 1 {
            std::fs::remove_file(&self.path)?;
        } else {
            let oldest = self.archive_path(self.files - 1);
            if oldest.exists() {
                std::fs::remove_file(oldest)?;
            }
            for index in (1..self.files - 1).rev() {
                let archive = self.archive_path(index);
                if archive.exists() {
                    std::fs::rename(archive, self.archive_path(index + 1))?;
                }
            }
            std::fs::rename(&self.path, self.archive_path(1))?;
        }
        self.file = File::create_new(&self.path)?;
        self.bytes = 0;
        Ok(())
    }

    pub fn write_record(&mut self, bytes: &[u8]) -> Result<()> {
        let size = bytes.len() as u64 + 1;
        ensure!(size <= self.limit, "evidence record exceeds file limit");
        if self.bytes + size > self.limit {
            self.rotate()?;
        }
        self.file.write_all(bytes)?;
        self.file.write_all(b"\n")?;
        self.bytes += size;
        Ok(())
    }

    pub fn finish(&self) -> Result<()> {
        self.file.sync_all()?;
        Ok(())
    }
}
