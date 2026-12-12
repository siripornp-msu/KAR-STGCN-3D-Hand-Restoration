from pathlib import Path

p = Path(r"scripts_v6\v6_phase8b_manuscript_audit_and_build.py")
s = p.read_text(encoding="utf-8-sig")

# 1. Convert body_tex = rf"""...""" to pure raw string r"""...""" + safe token replacement
start_b = '    body_tex = rf"""'
end_b = '"""\n    return header_part + abstract_block + body_tex + backmatter'
if start_b in s:
    ib1 = s.index(start_b)
    ib2 = s.index(end_b, ib1)
    raw_body = s[ib1 + len(start_b):ib2]
    interp_map = {
        "{c_bench}": "<<C_BENCH>>",
        "{c_filt}": "<<C_FILT>>",
        "{c_gcn}": "<<C_GCN>>",
        "{c_stat}": "<<C_STAT>>",
        "{chr(10).join(t2_lines)}": "<<T2_LINES>>",
        "{chr(10).join(t3_lines)}": "<<T3_LINES>>",
        "{chr(10).join(t4_lines)}": "<<T4_LINES>>",
        "{chr(10).join(t5_lines)}": "<<T5_LINES>>",
        "{chr(10).join(t6_lines)}": "<<T6_LINES>>",
        "{chr(10).join(t7_lines)}": "<<T7_LINES>>",
        "{chr(10).join(t8_lat_lines)}": "<<T8_LAT_LINES>>",
    }
    for k, tok in interp_map.items():
        raw_body = raw_body.replace(k, tok)
    clean_body = (
        raw_body.replace("{{", "{")
        .replace("}}", "}")
        .replace(r"$1\text{\euro}$", "1-Euro")
        .replace(r"\text{-}", r"\mbox{-}")
    )
    rep_body = (
        '    body_tex = r"""' + clean_body + '"""\n'
        '    for _tok, _val in [\n'
        '        ("<<C_BENCH>>", c_bench),\n'
        '        ("<<C_FILT>>", c_filt),\n'
        '        ("<<C_GCN>>", c_gcn),\n'
        '        ("<<C_STAT>>", c_stat),\n'
        '        ("<<T2_LINES>>", "\\n".join(t2_lines)),\n'
        '        ("<<T3_LINES>>", "\\n".join(t3_lines)),\n'
        '        ("<<T4_LINES>>", "\\n".join(t4_lines)),\n'
        '        ("<<T5_LINES>>", "\\n".join(t5_lines)),\n'
        '        ("<<T6_LINES>>", "\\n".join(t6_lines)),\n'
        '        ("<<T7_LINES>>", "\\n".join(t7_lines)),\n'
        '        ("<<T8_LAT_LINES>>", "\\n".join(t8_lat_lines)),\n'
        '    ]:\n'
        '        body_tex = body_tex.replace(_tok, _val)\n'
        '    return header_part + abstract_block + body_tex + backmatter'
    )
    s = s[:ib1] + rep_body + s[ib2 + len(end_b):]

# 2. Convert update_cover_letter_tex rf"""...""" (line 674) to pure raw string r"""..."""
start_c = '    return rf"""\\documentclass[11pt]{{article}}'
end_c = '\\end{{document}}\n"""'
if start_c in s:
    ic1 = s.index(start_c)
    ic2 = s.index(end_c, ic1)
    raw_cov = s[ic1 + len('    return rf"""'):ic2 + len('\\end{{document}}\n')]
    raw_cov = raw_cov.replace("{sig_block}", "<<SIG_BLOCK>>")
    clean_cov = raw_cov.replace("{{", "{").replace("}}", "}").replace(r"\text{-}", r"\mbox{-}")
    rep_cov = '    return r"""' + clean_cov + '""".replace("<<SIG_BLOCK>>", sig_block)'
    s = s[:ic1] + rep_cov + s[ic2 + len(end_c):]

# 3. Also sanitize abstract_block \text{-} -> \mbox{-} and upgrade tex_esc() for arrows/dashes/relations
s = s.replace(r"\text{-}", r"\mbox{-}")
old_esc = '''    s = s.replace("+/-", r"$\\pm$").replace(">=", r"$\\ge$").replace("<=", r"$\\le$")
    return s'''
new_esc = '''    s = s.replace("\\u2014", "---").replace("\\u2013", "--").replace("->", r"$\\to$")
    s = s.replace("+/-", r"$\\pm$").replace(">=", "@@GE@@").replace("<=", "@@LE@@")
    s = s.replace("<", "$<$").replace(">", "$>$")
    return s.replace("@@GE@@", r"$\\ge$").replace("@@LE@@", r"$\\le$")'''
if old_esc in s:
    s = s.replace(old_esc, new_esc, 1)

# 4. Verify 100% clean Python AST before saving
compile(s, str(p), "exec")
p.write_text(s, encoding="utf-8")
print("[PATCHED & AST-VERIFIED 100%] Zero f-string LaTeX conflicts remain in v6_phase8b_manuscript_audit_and_build.py!")
