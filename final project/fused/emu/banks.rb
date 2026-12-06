# Worst bank-conflict degree per shared-memory access of fused_tiled_kernel:
# for each warp and each load/store instruction, the largest number of
# DISTINCT addresses that fall into one of the 32 banks (1 = no conflict).
def degree(addrs, width)
  per_bank = Hash.new { |h, k| h[k] = {} }
  addrs.uniq.each { |a| width.times { |z| per_bank[(a + z) % 32][a] = true } }
  per_bank.values.map(&:size).max
end
[[32, 1], [64, 1], [64, 2], [64, 4], [96, 2], [128, 2], [128, 4]].each do |dd, tr|
  bk = 32 ; r = 32 * tr ; lq = dd + 4 ; lp = bk + 8 ; gg = dd / 32
  qs = 0 ; ks = qs + r * lq ; vs = ks + bk * lq ; ps = vs + bk * dd
  worst = Hash.new(0)
  8.times do |w|
    lanes = (0...32).map { |l| [l >> 3, l & 7] }
    rbase = ->(rg) { 4 * tr * w + rg }
    (0...dd).step(4) do |kk|
      tr.times { |m| worst[:q_load] = [worst[:q_load], degree(lanes.map { |rg, x| qs + (rbase.(rg) + 4 * m) * lq + kk }, 4)].max }
      4.times { |n| worst[:k_load] = [worst[:k_load], degree(lanes.map { |rg, x| ks + (x + 8 * n) * lq + kk }, 4)].max }
    end
    tr.times { |m| 4.times { |n| worst[:p_store] = [worst[:p_store], degree(lanes.map { |rg, x| ps + (rbase.(rg) + 4 * m) * lp + x + 8 * n }, 1)].max } }
    (0...bk).step(4) do |jj|
      tr.times { |m| worst[:p_load] = [worst[:p_load], degree(lanes.map { |rg, x| ps + (rbase.(rg) + 4 * m) * lp + jj }, 4)].max }
      4.times { |e| gg.times { |g| worst[:v_load] = [worst[:v_load], degree(lanes.map { |rg, x| vs + (jj + e) * dd + 4 * x + 32 * g }, 4)].max } }
    end
  end
  bytes = 4 * (ps + r * lp)
  puts format("d %3d  rows/block %3d  shared %6d B (%.1f KB)  conflict degree: %s", dd, r, bytes, bytes / 1024.0, worst.map { |k, v| "#{k} #{v}" }.join("  "))
end
