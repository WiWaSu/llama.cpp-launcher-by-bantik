use windows::{
    core::{w, PCWSTR},
    Win32::{
        Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1, DXGI_ADAPTER_DESC1, DXGI_ADAPTER_FLAG_SOFTWARE},
        System::Performance::{
            PdhAddEnglishCounterW, PdhCloseQuery, PdhCollectQueryData, PdhGetFormattedCounterArrayW, PdhOpenQueryW,
            PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_LARGE,
        },
    },
};

/// Видеопамять через DXGI (объём) и счётчик Windows «GPU Adapter Memory» (занято).
pub struct Gpu {
    query: isize,
    counter: isize,
    luid: String,
    buf: Vec<u64>,
    pub name: String,
    pub total: u64,
}

impl Gpu {
    pub fn open() -> Option<Gpu> {
        let desc = unsafe {
            let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
            let mut best: Option<DXGI_ADAPTER_DESC1> = None;
            let mut i = 0;
            while let Ok(adapter) = factory.EnumAdapters1(i) {
                i += 1;
                let Ok(d) = adapter.GetDesc1() else { continue };
                if d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                    continue;
                }
                if best.as_ref().map_or(true, |b| d.DedicatedVideoMemory > b.DedicatedVideoMemory) {
                    best = Some(d);
                }
            }
            best?
        };
        let name = String::from_utf16_lossy(&desc.Description).trim_end_matches('\0').trim().to_owned();
        let luid = format!("luid_0x{:08x}_0x{:08x}_", desc.AdapterLuid.HighPart as u32, desc.AdapterLuid.LowPart);
        let (mut query, mut counter) = (0isize, 0isize);
        unsafe {
            if PdhOpenQueryW(PCWSTR::null(), 0, &mut query) != 0 {
                return None;
            }
            if PdhAddEnglishCounterW(query, w!("\\GPU Adapter Memory(*)\\Dedicated Usage"), 0, &mut counter) != 0 {
                PdhCloseQuery(query);
                return None;
            }
        }
        Some(Gpu { query, counter, luid, buf: Vec::new(), name, total: desc.DedicatedVideoMemory as u64 })
    }

    pub fn used(&mut self) -> Option<u64> {
        unsafe {
            if PdhCollectQueryData(self.query) != 0 {
                return None;
            }
            let (mut size, mut count) = (0u32, 0u32);
            PdhGetFormattedCounterArrayW(self.counter, PDH_FMT_LARGE, &mut size, &mut count, None);
            if size == 0 {
                return None;
            }
            self.buf.resize((size as usize).div_ceil(8), 0);
            let items = self.buf.as_mut_ptr() as *mut PDH_FMT_COUNTERVALUE_ITEM_W;
            if PdhGetFormattedCounterArrayW(self.counter, PDH_FMT_LARGE, &mut size, &mut count, Some(items)) != 0 {
                return None;
            }
            let mut sum = 0u64;
            for it in std::slice::from_raw_parts(items, count as usize) {
                let name = it.szName.to_string().unwrap_or_default().to_ascii_lowercase();
                if name.starts_with(&self.luid) {
                    sum += it.FmtValue.Anonymous.largeValue.max(0) as u64;
                }
            }
            Some(sum)
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            PdhCloseQuery(self.query);
        }
    }
}
