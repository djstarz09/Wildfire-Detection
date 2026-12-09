
import { useEffect, useState } from "react";
import { useAuth } from "../context/AuthContext";
import { supabase } from "../services/supabase";
import { jsPDF } from "jspdf";

// Convert a Supabase image URL into JPEG data for the PDF.
async function getImageData(path) {
  if (!path) return null;

  const { data, error } = await supabase.storage
    .from("wildfire-uploads")
    .createSignedUrl(path, 60);

  if (error || !data?.signedUrl) {
    throw new Error("Could not retrieve the uploaded image.");
  }

  const response = await fetch(data.signedUrl);

  if (!response.ok) {
    throw new Error("Could not download the uploaded image.");
  }

  const blob = await response.blob();
  const objectUrl = URL.createObjectURL(blob);

  try {
    const image = new Image();

    await new Promise((resolve, reject) => {
      image.onload = resolve;
      image.onerror = reject;
      image.src = objectUrl;
    });

    const canvas = document.createElement("canvas");
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;

    const ctx = canvas.getContext("2d");
    ctx.drawImage(image, 0, 0);

    return canvas.toDataURL("image/jpeg", 0.88);
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

export default function History() {
  const { user } = useAuth();

  const [rows, S] = useState([]);
  const [loading, L] = useState(true);

  useEffect(() => {
    if (!user?.id) {
      S([]);
      L(false);
      return;
    }

    let active = true;

    async function loadHistory() {
      L(true);

      const { data, error } = await supabase
        .from("assessments")
        .select("*")
        .eq("user_id", user.id)
        .order("created_at", { ascending: false });

      if (active) {
        if (error) {
          console.error("History loading failed:", error);
          S([]);
        } else {
          S(data || []);
        }

        L(false);
      }
    }

    loadHistory();

    return () => {
      active = false;
    };
  }, [user?.id]);

  // Generate a professional PDF report.
  async function pdf(r) {
    try {
      const d = new jsPDF("p", "mm", "a4");

      const pageWidth = 210;
      const margin = 16;
      const contentWidth = pageWidth - margin * 2;

      const navy = [23, 45, 54];
      const green = [30, 145, 105];
      const light = [241, 246, 246];
      const dark = [39, 52, 59];
      const muted = [105, 119, 125];
      const red = [190, 65, 55];

      const isFire = String(r.prediction).toLowerCase() === "fire";

      let y = 0;

      function addFooter() {
        const pageHeight = 297;

        d.setDrawColor(220, 228, 228);
        d.line(margin, pageHeight - 17, pageWidth - margin, pageHeight - 17);

        d.setFontSize(8);
        d.setTextColor(...muted);
        d.text("WildfireAI | Experimental image screening", margin, pageHeight - 10);
        d.text(
          `Page ${d.internal.getCurrentPageInfo().pageNumber}`,
          pageWidth - margin,
          pageHeight - 10,
          { align: "right" }
        );
      }

      function checkSpace(height) {
        if (y + height > 270) {
          addFooter();
          d.addPage();
          y = 18;
        }
      }

      function addSection(title) {
        checkSpace(13);

        d.setFont("helvetica", "bold");
        d.setFontSize(11);
        d.setTextColor(...green);
        d.text(title.toUpperCase(), margin, y);

        y += 7;
      }

      function addParagraph(text, fontSize = 9.5) {
        if (!text) return;

        d.setFont("helvetica", "normal");
        d.setFontSize(fontSize);
        d.setTextColor(...dark);

        const lines = d.splitTextToSize(
          String(text),
          contentWidth
        );

        for (const line of lines) {
          checkSpace(6);
          d.text(line, margin, y);
          y += 5;
        }

        y += 3;
      }

      // Header
      d.setFillColor(...navy);
      d.rect(0, 0, pageWidth, 43, "F");

      d.setFont("helvetica", "bold");
      d.setFontSize(19);
      d.setTextColor(255, 255, 255);
      d.text("WILDFIRE AI", margin, 17);

      d.setFont("helvetica", "normal");
      d.setFontSize(8.5);
      d.setTextColor(210, 225, 228);
      d.text("AI-POWERED WILDFIRE IMAGE ASSESSMENT", margin, 24);

      d.setFont("helvetica", "bold");
      d.setFontSize(9);
      d.setTextColor(255, 255, 255);
      d.text("ASSESSMENT REPORT", pageWidth - margin, 17, {
        align: "right"
      });

      d.setFont("helvetica", "normal");
      d.setFontSize(8);
      d.text(
        new Date(r.created_at).toLocaleDateString(),
        pageWidth - margin,
        24,
        { align: "right" }
      );

      y = 53;

      // Uploaded image
      addSection("01 | Uploaded image");

      const imageX = margin;
      const imageY = y;
      const imageW = contentWidth;
      const imageH = 72;

      try {
        const imageData = await getImageData(r.image_path);

        if (imageData) {
          d.setFillColor(...light);
          d.roundedRect(imageX, imageY, imageW, imageH, 3, 3, "F");

          d.addImage(
            imageData,
            "JPEG",
            imageX + 2,
            imageY + 2,
            imageW - 4,
            imageH - 4,
            undefined,
            "FAST"
          );
        }
      } catch (imageError) {
        console.error("PDF image error:", imageError);

        d.setFillColor(...light);
        d.roundedRect(imageX, imageY, imageW, imageH, 3, 3, "F");

        d.setFontSize(10);
        d.setTextColor(...muted);
        d.text(
          "Uploaded image could not be retrieved.",
          pageWidth / 2,
          imageY + 37,
          { align: "center" }
        );
      }

      y += imageH + 12;

      // Prediction summary cards
      addSection("02 | Prediction summary");

      const gap = 5;
      const cardW = (contentWidth - gap * 2) / 3;
      const cardH = 25;

      const cards = [
        {
          title: "PREDICTION",
          value: String(r.prediction || "Unknown").toUpperCase(),
          color: isFire ? red : green
        },
        {
          title: "CONFIDENCE",
          value: `${(Number(r.confidence || 0) * 100).toFixed(2)}%`,
          color: navy
        },
        {
          title: "RISK LEVEL",
          value: String(r.risk_level || "Not specified"),
          color: isFire ? red : green
        }
      ];

      cards.forEach((card, index) => {
        const x = margin + index * (cardW + gap);

        d.setFillColor(...light);
        d.roundedRect(x, y, cardW, cardH, 2, 2, "F");

        d.setFontSize(7);
        d.setFont("helvetica", "bold");
        d.setTextColor(...muted);
        d.text(card.title, x + 4, y + 7);

        d.setFontSize(11);
        d.setTextColor(...card.color);
        d.text(
          d.splitTextToSize(card.value, cardW - 8),
          x + 4,
          y + 17
        );
      });

      y += cardH + 12;

      // Assessment information
      addSection("03 | Assessment details");

      const details = [
        ["Image filename", r.file_name],
        ["Assessment ID", r.id],
        ["Date and time", new Date(r.created_at).toLocaleString()],
        ["AI model", r.model_name],
        ["Confidence", `${(Number(r.confidence || 0) * 100).toFixed(2)}%`]
      ];

      details.forEach(([label, value]) => {
        checkSpace(9);

        d.setFont("helvetica", "bold");
        d.setFontSize(9);
        d.setTextColor(...muted);
        d.text(`${label}:`, margin, y);

        d.setFont("helvetica", "normal");
        d.setTextColor(...dark);

        const lines = d.splitTextToSize(
          String(value || "Not available"),
          125
        );

        d.text(lines, margin + 43, y);
        y += Math.max(7, lines.length * 5);
      });

      y += 5;

      // Model assessment
      addSection("04 | AI assessment");

      addParagraph(
        r.assessment ||
        "No additional assessment description is available."
      );

      // Precautions based on the prediction
      addSection("05 | Recommended precautions");

      const precautions = isFire
        ? [
            "Do not approach the suspected fire area.",
            "Maintain a safe distance and avoid entering smoke-affected areas.",
            "Verify the situation using trusted official alerts.",
            "If the concern is credible, notify local forest or fire authorities.",
            "Follow instructions issued by emergency services."
          ]
        : [
            "A no-fire result does not guarantee that the area is safe.",
            "Smoke or fire may be distant, obscured, or missed by the model.",
            "Check official forest fire alerts and local advisories.",
            "If you observe signs of fire or smoke, maintain distance and notify the appropriate authorities."
          ];

      precautions.forEach((item, index) => {
        addParagraph(`${index + 1}. ${item}`, 9);
      });

      // Disclaimer
      checkSpace(30);

      d.setFillColor(250, 245, 232);
      d.roundedRect(margin, y, contentWidth, 25, 2, 2, "F");

      d.setFont("helvetica", "bold");
      d.setFontSize(9);
      d.setTextColor(130, 92, 30);
      d.text("IMPORTANT SAFETY NOTICE", margin + 4, y + 7);

      d.setFont("helvetica", "normal");
      d.setFontSize(8);
      d.setTextColor(...dark);

      const disclaimer =
        "WildfireAI is an experimental image-screening tool, not an emergency service or a substitute for professional assessment. Never rely on a negative prediction to establish that an area is safe.";

      const disclaimerLines = d.splitTextToSize(
        disclaimer,
        contentWidth - 8
      );

      d.text(disclaimerLines, margin + 4, y + 13);

      // Add footer to every page
      const totalPages = d.internal.getNumberOfPages();

      for (let page = 1; page <= totalPages; page++) {
        d.setPage(page);
        addFooter();
      }

      d.save(`WildfireAI-Report-${String(r.id).slice(0, 8)}.pdf`);

    } catch (error) {
      console.error("PDF generation error:", error);
      alert(error.message || "Could not generate the assessment PDF.");
    }
  }

  async function remove(r) {
    if (!confirm("Delete this assessment and its uploaded image?")) {
      return;
    }

    const { error: imageError } = await supabase.storage
      .from("wildfire-uploads")
      .remove([r.image_path]);

    if (imageError) {
      alert("Could not delete the uploaded image: " + imageError.message);
      return;
    }

    const { error } = await supabase
      .from("assessments")
      .delete()
      .eq("id", r.id)
      .eq("user_id", user.id);

    if (!error) {
      S(old => old.filter(x => x.id !== r.id));
    } else {
      alert("Could not delete assessment: " + error.message);
    }
  }

  return (
    <>
      <div className="top">
        <div>
          <p className="eyebrow">YOUR RECORDS</p>
          <h1>Assessment history</h1>
          <p className="muted">
            Only your account's saved assessments are shown.
          </p>
        </div>
      </div>

      <section className="panel">
        {loading ? (
          <p>Loading…</p>
        ) : rows.length === 0 ? (
          <p className="muted">No saved assessments yet.</p>
        ) : (
          <div className="tablewrap">
            <table>
              <thead>
                <tr>
                  <th>Date</th>
                  <th>Image name</th>
                  <th>Result</th>
                  <th>Confidence</th>
                  <th>Risk</th>
                  <th>Actions</th>
                </tr>
              </thead>

              <tbody>
                {rows.map(r => (
                  <tr key={r.id}>
                    <td>{new Date(r.created_at).toLocaleString()}</td>
                    <td>{r.file_name}</td>
                    <td>
                      <span className={"pill " + r.prediction}>
                        {r.prediction}
                      </span>
                    </td>
                    <td>
                      {(Number(r.confidence || 0) * 100).toFixed(1)}%
                    </td>
                    <td>{r.risk_level}</td>
                    <td>
                      <button
                        className="textbtn"
                        onClick={() => pdf(r)}
                      >
                        Download PDF
                      </button>

                      <button
                        className="textbtn dangertext"
                        onClick={() => remove(r)}
                      >
                        Delete
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}
