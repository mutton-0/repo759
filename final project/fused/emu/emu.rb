# Phase-by-phase emulation of the fused kernels (index maps, barriers,
# shuffles, online-softmax recurrences), in double precision, against a
# direct reference. Shared memory tracks, per phase (= between barriers),
# which thread wrote / read each cell and raises on a cross-thread
# write->read or read->write inside one phase, and on out-of-range indices.
NEG = -Float::INFINITY

class Shared
  def initialize(n) ; @a = Array.new(n, :uninit) ; @n = n ; sync ; end
  def sync ; @w = {} ; @r = {} ; end
  def chk(i) ; raise "shared index #{i} out of #{@n}" if i < 0 || i >= @n ; end
  def rd(i, t)
    chk(i)
    raise "race: cell #{i} written by #{@w[i]} read by #{t} in one phase" if @w.key?(i) && @w[i] != t
    raise "read of uninitialized shared cell #{i}" if @a[i] == :uninit
    (@r[i] ||= {})[t] = true
    @a[i]
  end
  def wr(i, v, t)
    chk(i)
    raise "race: cell #{i} written by #{@w[i]} and #{t}" if @w.key?(i) && @w[i] != t
    raise "race: cell #{i} read by others then written by #{t}" if @r.key?(i) && @r[i].keys.any? { |x| x != t }
    @w[i] = t
    @a[i] = v
  end
end

class Global
  def initialize(a, name) ; @a = a ; @name = name ; @writes = Hash.new(0) ; end
  attr_reader :a, :writes
  def rd(i) ; raise "#{@name} index #{i} out of #{@a.size}" if i < 0 || i >= @a.size ; @a[i] ; end
  def wr(i, v) ; raise "#{@name} index #{i} out of #{@a.size}" if i < 0 || i >= @a.size ; @writes[i] += 1 ; @a[i] = v ; end
end

def reference(q, k, v, nq, nk, d)
  o = Array.new(nq * d, 0.0)
  nq.times do |i|
    s = (0...nk).map { |j| (0...d).sum { |c| q[i * d + c] * k[j * d + c] } / Math.sqrt(d) }
    m = s.max
    e = s.map { |x| Math.exp(x - m) }
    l = e.sum
    d.times { |c| o[i * d + c] = (0...nk).sum { |j| e[j] * v[j * d + c] } / l }
  end
  o
end

def row_block_threads(d) ; d <= 256 ? 256 : (d <= 1024 ? (d + 31) / 32 * 32 : 0) ; end

# ---- f1: fused_row_kernel ----
def f1(qg, kg, vg, og, nq, nk, d)
  tt = row_block_threads(d)
  scale = 1.0 / Math.sqrt(d)
  dpad = (d + 3) & ~3
  size = dpad + 32 + tt + ((nk + 3) & ~3)
  nq.times do |i|
    sm = Shared.new(size)
    q0 = 0 ; part0 = dpad + 32 ; s0 = part0 + tt
    tt.times { |t| c = t ; while c < d ; sm.wr(q0 + c, qg.rd(i * d + c), t) ; c += tt ; end }
    sm.sync
    m = Array.new(tt, NEG)
    tt.times do |t|
      j = t
      while j < nk
        v = scale * (0...d).sum { |c| sm.rd(q0 + c, t) * kg.rd(j * d + c) }
        sm.wr(s0 + j, v, t) ; m[t] = [m[t], v].max ; j += tt
      end
    end
    mx = m.max ; sm.sync
    sum = Array.new(tt, 0.0)
    tt.times do |t|
      j = t
      while j < nk
        e = Math.exp(sm.rd(s0 + j, t) - mx) ; sm.wr(s0 + j, e, t) ; sum[t] += e ; j += tt
      end
    end
    total = sum.sum ; sm.sync
    pp = tt / d
    tt.times do |t|
      next unless t < pp * d
      p = t / d ; c = t - p * d ; acc = 0.0 ; j = p
      while j < nk ; acc += sm.rd(s0 + j, t) * vg.rd(j * d + c) ; j += pp ; end
      sm.wr(part0 + t, acc, t)
    end
    sm.sync
    tt.times do |t|
      next unless t < d
      tot = 0.0 ; pp.times { |p| tot += sm.rd(part0 + p * d + t, t) }
      og.wr(i * d + t, tot / total)
    end
  end
end

# ---- f2 / f2s: fused_online_kernel + fused_merge_kernel ----
def split(nq, nk, d, sms)
  tt = row_block_threads(d)
  chunks = (nk + tt - 1) / tt
  g = [[2 * sms / nq, chunks].min, 1].max
  seg = ((nk + g - 1) / g + tt - 1) / tt * tt
  [(nk + seg - 1) / seg, seg]
end

def online_kernel(qg, kg, vg, og, w, nq, nk, d, seg, gg)
  tt = row_block_threads(d)
  scale = 1.0 / Math.sqrt(d)
  dpad = (d + 3) & ~3
  nq.times do |i| gg.times do |g|
    sm = Shared.new(dpad + 32 + 2 * tt)
    q0 = 0 ; part0 = dpad + 32 ; e0 = part0 + tt
    tt.times { |t| c = t ; while c < d ; sm.wr(q0 + c, qg.rd(i * d + c), t) ; c += tt ; end }
    sm.sync
    pp = tt / d
    jb = g * seg ; je = [nk, jb + seg].min
    raise "empty segment" unless jb < je
    m_run = Array.new(tt, NEG) ; l_run = Array.new(tt, 0.0) ; acc = Array.new(tt, 0.0)
    j0 = jb
    while j0 < je
      sc = Array.new(tt, NEG)
      tt.times { |t| j = j0 + t ; sc[t] = scale * (0...d).sum { |c| sm.rd(q0 + c, t) * kg.rd(j * d + c) } if j < je }
      red = sc.max ; sm.sync            # block_reduce<true>
      m_new = (0...tt).map { |t| [m_run[t], red].max }
      alpha = (0...tt).map { |t| Math.exp(m_run[t] - m_new[t]) }
      raise "nan alpha" if alpha.any?(&:nan?)
      ej = (0...tt).map { |t| Math.exp(sc[t] - m_new[t]) }
      tt.times { |t| sm.wr(e0 + t, ej[t], t) }
      rs = ej.sum ; sm.sync             # block_reduce<false>
      tt.times { |t| l_run[t] = l_run[t] * alpha[t] + rs }
      tt.times do |t|
        next unless t < pp * d
        p = t / d ; c = t - p * d
        n = [tt, je - j0].min ; a = 0.0 ; jj = p
        while jj < n ; a += sm.rd(e0 + jj, t) * vg.rd((j0 + jj) * d + c) ; jj += pp ; end
        acc[t] = acc[t] * alpha[t] + a
      end
      m_run = m_new
      j0 += tt
      # (no barrier here in the kernel; the next phase only writes red)
    end
    sm.sync   # stands for the two barriers of the next block_reduce / final sync ordering
    tt.times { |t| sm.wr(part0 + t, acc[t], t) if t < pp * d }
    sm.sync
    tt.times do |t|
      next unless t < d
      tot = 0.0 ; pp.times { |p| tot += sm.rd(part0 + p * d + t, t) }
      if w.nil?
        og.wr(i * d + t, tot / l_run[t])
      else
        base = (i * gg + g) * (d + 2)
        w.wr(base + 2 + t, tot)
        if t == 0 ; w.wr(base, m_run[t]) ; w.wr(base + 1, l_run[t]) ; end
      end
    end
  end end
end

def f2(qg, kg, vg, og, nq, nk, d) ; online_kernel(qg, kg, vg, og, nil, nq, nk, d, nk, 1) ; end

def f2s(qg, kg, vg, og, nq, nk, d, sms)
  gg, seg = split(nq, nk, d, sms)
  return [f2(qg, kg, vg, og, nq, nk, d), 1][1] if gg == 1
  w = Global.new(Array.new(nq * gg * (d + 2), :uninit), "W")
  online_kernel(qg, kg, vg, og, w, nq, nk, d, seg, gg)
  raise "W not fully written" if w.a.any? { |x| x == :uninit }
  nq.times do |i| d.times do |c|
    base = i * gg * (d + 2)
    mm = (0...gg).map { |g| w.rd(base + g * (d + 2)) }.max
    num = 0.0 ; den = 0.0
    gg.times { |g| pg = base + g * (d + 2) ; a = Math.exp(w.rd(pg) - mm) ; num += a * w.rd(pg + 2 + c) ; den += a * w.rd(pg + 1) }
    og.wr(i * d + c, num / den)
  end end
  gg
end

# ---- f3: fused_tiled_kernel<D, TR> ----
def f3(qg, kg, vg, og, nq, nk, dd, tr, banks = nil)
  threads = 256 ; bk = 32
  r = 32 * tr ; tk = bk / 8 ; gg = dd / 32 ; lq = dd + 4 ; lp = bk + 8 ; d4 = dd / 4
  scale = 1.0 / Math.sqrt(dd)
  qs = 0 ; ks = qs + r * lq ; vs = ks + bk * lq ; ps = vs + bk * dd
  size = ps + r * lp
  raise "offsets not multiples of 4" unless [qs, ks, vs, ps].all? { |x| x % 4 == 0 }
  f4 = lambda { |sm, base, t| raise "unaligned float4 at #{base}" if base % 4 != 0 ; (0..3).map { |z| sm.rd(base + z, t) } }
  ((nq + r - 1) / r).times do |blk|
    sm = Shared.new(size)
    i0 = blk * r
    rg = ->(t) { (t & 31) >> 3 } ; xx = ->(t) { (t & 31) & 7 }
    rbase = ->(t) { 4 * tr * (t >> 5) + rg.(t) }
    threads.times do |t|
      f = t
      while f < r * d4
        rr = f / d4 ; c = 4 * (f % d4)
        4.times { |z| sm.wr(qs + rr * lq + c + z, (i0 + rr < nq ? qg.rd((i0 + rr) * dd + c + z) : 0.0), t) }
        f += threads
      end
    end
    m_run = Array.new(threads) { Array.new(tr, NEG) }
    l_run = Array.new(threads) { Array.new(tr, 0.0) }
    acc = Array.new(threads) { Array.new(tr) { Array.new(gg) { [0.0] * 4 } } }
    j0 = 0
    while j0 < nk
      threads.times do |t|
        f = t
        while f < bk * d4
          rr = f / d4 ; c = 4 * (f % d4)
          4.times do |z|
            ok = j0 + rr < nk
            sm.wr(ks + rr * lq + c + z, (ok ? kg.rd((j0 + rr) * dd + c + z) : 0.0), t)
            sm.wr(vs + rr * dd + c + z, (ok ? vg.rd((j0 + rr) * dd + c + z) : 0.0), t)
          end
          f += threads
        end
      end
      sm.sync
      s = Array.new(threads) { Array.new(tr) { [0.0] * tk } }
      threads.times do |t|
        kk = 0
        while kk < dd
          a = (0...tr).map { |m| f4.(sm, qs + (rbase.(t) + 4 * m) * lq + kk, t) }
          b = (0...tk).map { |n| f4.(sm, ks + (xx.(t) + 8 * n) * lq + kk, t) }
          if banks && blk == 0 && j0 == 0
            banks[[:q, t >> 5, kk]] << [(qs + (rbase.(t)) * lq + kk) % 32, qs + rbase.(t) * lq + kk]
            banks[[:k, t >> 5, kk]] << [(ks + xx.(t) * lq + kk) % 32, ks + xx.(t) * lq + kk]
          end
          tr.times { |m| tk.times { |n| 4.times { |z| s[t][m][n] += a[m][z] * b[n][z] } } }
          kk += 4
        end
      end
      alpha = Array.new(threads) { [0.0] * tr }
      tr.times do |m|
        mx = Array.new(threads, NEG)
        threads.times do |t|
          tk.times do |n|
            s[t][m][n] = (j0 + xx.(t) + 8 * n < nk) ? s[t][m][n] * scale : NEG
            mx[t] = [mx[t], s[t][m][n]].max
          end
        end
        [1, 2, 4].each { |o| mx = (0...threads).map { |t| [mx[t], mx[t ^ o]].max } }
        sum = Array.new(threads, 0.0)
        threads.times do |t|
          mm = [mx[t], m_run[t][m]].max
          alpha[t][m] = Math.exp(m_run[t][m] - mm)
          raise "nan alpha" if alpha[t][m].nan?
          m_run[t][m] = mm
          tk.times do |n|
            p = Math.exp(s[t][m][n] - mm)
            sm.wr(ps + (rbase.(t) + 4 * m) * lp + xx.(t) + 8 * n, p, t)
            sum[t] += p
          end
        end
        [1, 2, 4].each { |o| sum = (0...threads).map { |t| sum[t] + sum[t ^ o] } }
        threads.times { |t| l_run[t][m] = l_run[t][m] * alpha[t][m] + sum[t] }
      end
      sm.sync
      threads.times do |t|
        tr.times { |m| gg.times { |g| 4.times { |z| acc[t][m][g][z] *= alpha[t][m] } } }
        jj = 0
        while jj < bk
          pr = (0...tr).map { |m| f4.(sm, ps + (rbase.(t) + 4 * m) * lp + jj, t) }
          4.times do |e|
            gg.times do |g|
              v = f4.(sm, vs + (jj + e) * dd + 4 * xx.(t) + 32 * g, t)
              tr.times { |m| 4.times { |z| acc[t][m][g][z] += pr[m][e] * v[z] } }
            end
          end
          jj += 4
        end
      end
      sm.sync
      j0 += bk
    end
    threads.times do |t|
      tr.times do |m|
        i = i0 + rbase.(t) + 4 * m
        next unless i < nq
        inv = 1.0 / l_run[t][m]
        gg.times { |g| 4.times { |z| og.wr(i * dd + 4 * xx.(t) + 32 * g + z, acc[t][m][g][z] * inv) } }
      end
    end
  end
end

def run_case(name, nq, nk, d, sms = 48)
  rng = Random.new(759 + nq * 7 + nk * 3 + d)
  q = Array.new(nq * d) { rng.rand * 2 - 1 } ; k = Array.new(nk * d) { rng.rand * 2 - 1 } ; v = Array.new(nk * d) { rng.rand * 2 - 1 }
  ref = reference(q, k, v, nq, nk, d)
  og = Global.new(Array.new(nq * d, :uninit), "O")
  qg = Global.new(q, "Q") ; kg = Global.new(k, "K") ; vg = Global.new(v, "V")
  extra = ""
  case name
  when "f1" then f1(qg, kg, vg, og, nq, nk, d)
  when "f2" then f2(qg, kg, vg, og, nq, nk, d)
  when "f2s" then extra = " segments #{f2s(qg, kg, vg, og, nq, nk, d, sms)}"
  when "f3a" then f3(qg, kg, vg, og, nq, nk, d, 1)
  when "f3b" then f3(qg, kg, vg, og, nq, nk, d, 2)
  when "f3c" then f3(qg, kg, vg, og, nq, nk, d, 4)
  end
  raise "#{name}: output cells not written" if og.a.any? { |x| x == :uninit }
  raise "#{name}: output cell written twice" if og.writes.values.any? { |x| x != 1 }
  err = (0...nq * d).map { |i| (og.a[i] - ref[i]).abs }.max
  puts format("%-4s Nq %4d Nk %5d d %3d  max_err %.2e%s  %s", name, nq, nk, d, err, extra, err < 1e-12 ? "ok" : "WRONG")
  raise "wrong result" unless err < 1e-12
end

if __FILE__ == $0
  cases = [
    ["f1", 3, 33, 17], ["f1", 2, 300, 64], ["f1", 2, 513, 32], ["f1", 1, 40, 300], ["f1", 2, 1, 64], ["f1", 2, 700, 128],
    ["f2", 3, 33, 17], ["f2", 2, 300, 64], ["f2", 2, 513, 32], ["f2", 1, 40, 300], ["f2", 2, 1, 64], ["f2", 1, 700, 300], ["f2", 2, 256, 64], ["f2", 2, 257, 128],
    ["f2s", 1, 1024, 64], ["f2s", 1, 1300, 32], ["f2s", 3, 2000, 17], ["f2s", 1, 256, 64], ["f2s", 1, 257, 64], ["f2s", 2, 5000, 4], ["f2s", 100, 300, 32],
    ["f3a", 1, 1, 32], ["f3a", 33, 45, 32], ["f3a", 70, 64, 64], ["f3a", 5, 100, 96],
    ["f3b", 1, 31, 32], ["f3b", 70, 45, 32], ["f3b", 64, 33, 64], ["f3b", 129, 96, 32], ["f3b", 3, 40, 128],
    ["f3c", 1, 33, 32], ["f3c", 130, 45, 32], ["f3c", 128, 64, 64],
  ]
  cases.each { |c| run_case(*c) }
  puts "all emulated cases ok"
end
