import clientPromise from '../../lib/mongodb';

export default async function handler(req, res) {
  try {
    const client = await clientPromise;
    const db = client.db("your_database_name");

    // Simple test query
    const test = await db.collection("test").find({}).limit(1).toArray();
    
    res.json({ status: 'Connected successfully to MongoDB!', data: test });
  } catch (e) {
    console.error(e);
    res.status(500).json({ error: 'Failed to connect to MongoDB', details: e.message });
  }
}
